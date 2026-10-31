#include <ostream>
// Experimental single-vote region elimination. Exact for the fixed empirical
// prior, NOT a certified approximation of the continuous utility prior.
// The learner never receives the simulated true utility or winner.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>
#include "semantic_gap.hpp"

struct SoftRegionParams {
    double theta = .05, delta = .01, alpha = .5, lambda = 2.;
    int top_k = 32, target_gap = 2;
    bool repetition_cost = true;
};
struct SoftRegionDecision {
    P4GapQuery query;
    double phi = 0, gain = 0, max_gain = 0, best_zero_cost_gain = 0;
    double information = 0, p_plus = 0, cost = 0;
    int gap = -1, active_before = 0;
};

// The floor is separate from the score. All entries here use full posterior
// masses, including inactive candidates, and the same potential normalization.
inline int study_pick_qualified(const std::vector<SoftRegionDecision>& pool,
    double floor, double lambda, double eta, bool lexicographic) {
    int pick=-1;double best_score=-INFINITY,best_cost=INFINITY;
    for(size_t i=0;i<pool.size();++i) {
        const auto& q=pool[i];if(q.gain<floor)continue;
        double score=SCORE_ENTROPY_WEIGHT*q.information+lambda*q.gain/q.phi-eta*q.cost;
        bool better=lexicographic
            ?(q.cost<best_cost || (q.cost==best_cost && score>best_score))
            :(score>best_score);
        if(better){pick=i;best_score=score;best_cost=q.cost;}
    }
    return pick;
}

struct SoftRegionElimination {
    int point;
    double posterior, prior, ratio;
};

class SoftRegionState {
    const std::vector<float>& points_;
    const std::vector<double>& particles_;
    int d_, k_, n_;
    SoftRegionParams par_;
    std::vector<int> labels_, point_id_;
    std::vector<double> weights_, mass_, prior_;
    std::vector<unsigned char> active_;
    size_t study_reactivations_=0, study_deactivations_=0;
    std::vector<P4GapQuery> history_;
    std::unordered_map<int,std::vector<double>> utilities_;

    const std::vector<double>& utility(int point) {
        auto it = utilities_.find(point);
        if (it != utilities_.end()) return it->second;
        std::vector<double> values(n_,0.);
        for (int s=0;s<n_;++s)
            for (int j=0;j<d_;++j)
                values[s] += particles_[(size_t)s*d_+j]*(double)points_[(size_t)point*d_+j];
        return utilities_.emplace(point,std::move(values)).first->second;
    }
    P4GapQuery query(int a, int b) const {
        std::vector<double> w(d_);
        for (int j=0;j<d_;++j) w[j]=(double)points_[(size_t)a*d_+j]-(double)points_[(size_t)b*d_+j];
        return p4_gap_query(w,0,a,b);
    }
    void refresh() {
        const auto previous_active=active_;
        std::fill(mass_.begin(),mass_.end(),0.);
        for (int s=0;s<n_;++s) mass_[labels_[s]]+=weights_[s];
        last_eliminations.clear();
        for (size_t i=0;i<mass_.size();++i) {
            const bool was_active=active_[i];
            // Activity only filters proposals. Keep all posterior mass and
            // allow new evidence to restore a previously inactive candidate.
            active_[i]=mass_[i]>par_.delta*prior_[i];
            if (was_active && !active_[i]) {
                last_eliminations.push_back({point_id_[i],mass_[i],prior_[i],mass_[i]/prior_[i]});
            }
        }
        for(size_t i=0;i<active_.size();++i) {
            study_reactivations_+=!previous_active[i] && active_[i];
            study_deactivations_+=previous_active[i] && !active_[i];
        }
    }
    double phi(const std::vector<double>& m) const {
        // O(K), with pairwise accumulation to avoid subtracting large squares.
        double sum=0., value=0.;
        for (size_t i=0;i<m.size();++i) if (active_[i]) {
            double r=std::sqrt(std::max(0.,m[i])); value+=sum*r; sum+=r;
        }
        return value;
    }
    double study_full_phi(const std::vector<double>& m) const {
        // O(K), with pairwise accumulation to avoid subtracting large squares.
        double sum=0., value=0.;
        for (size_t i=0;i<m.size();++i) {
            double r=std::sqrt(std::max(0.,m[i])); value+=sum*r; sum+=r;
        }
        return value;
    }
    static double entropy(const std::vector<double>& m) {
        double h=0.;
        for (double x:m) if (x>0) h-=x*std::log2(x);
        return h;
    }
public:
    std::vector<SoftRegionElimination> last_eliminations;
    bool degenerate = false;
    SoftRegionState(const std::vector<float>& C,int d,const std::vector<double>& P,
                    const std::vector<int32_t>& original_labels,SoftRegionParams par)
        :points_(C),particles_(P),d_(d),k_((int)C.size()/d),n_((int)original_labels.size()),par_(par) {
        if (n_<=0 || P.size()!=(size_t)n_*d || !(par.theta>=0 && par.theta<.5) ||
            !(par.delta>0 && par.delta<1) || !(par.alpha>0 && par.alpha<=1) || par.top_k<2 || par.target_gap<1)
            throw std::invalid_argument("invalid noisy soft-region parameters");
        std::vector<int> count(k_,0),map(k_,-1);
        for (auto i:original_labels) { if(i<0||i>=k_) throw std::invalid_argument("invalid region label"); ++count[i]; }
        for (int i=0;i<k_;++i) if(count[i]) {map[i]=(int)point_id_.size();point_id_.push_back(i);prior_.push_back((double)count[i]/n_);}
        for (auto i:original_labels) labels_.push_back(map[i]);
        weights_.assign(n_,1./n_);mass_=prior_;active_.assign(prior_.size(),1);
    }
    void smc_import(const std::vector<int32_t>& raw,const std::vector<double>& weights,bool moved) {
        if(raw.size()!=(size_t)n_ || weights.size()!=(size_t)n_)throw std::invalid_argument("SMC size mismatch");
        std::vector<int> map(k_,-1);for(size_t i=0;i<point_id_.size();++i)map[point_id_[i]]=i;
        for(int s=0;s<n_;++s){int p=raw[s];if(map[p]<0){map[p]=point_id_.size();point_id_.push_back(p);prior_.push_back(0.);mass_.push_back(0.);active_.push_back(1);}labels_[s]=map[p];}
        weights_=weights;if(moved)utilities_.clear();refresh();
    }
    void smc_sync_history(const std::vector<P4GapQuery>& h){history_=h;}
    void study_activity(std::ostream& os) const {
        size_t recovered=0; double inactive_mass=0.;
        for(size_t i=0;i<mass_.size();++i) if(!active_[i]) {
            inactive_mass+=mass_[i];
            if(mass_[i]>par_.delta*prior_[i])++recovered;
        }
        os<<"{\"active\":"<<active_count()<<",\"reactivations\":"<<study_reactivations_
          <<",\"deactivations\":"<<study_deactivations_<<",\"recovered_inactive\":"<<recovered
          <<",\"inactive_mass\":"<<inactive_mass<<"}"<<std::endl;
    }
    int active_count() const {return (int)std::count(active_.begin(),active_.end(),1);}
    int represented_regions() const {return (int)prior_.size();}
    int votes() const {return (int)history_.size();}
    int result() const {
        if(degenerate || active_count()!=1) return -1;
        for(size_t i=0;i<active_.size();++i) if(active_[i]) return point_id_[i];
        return -1;
    }
    double max_posterior() const {return *std::max_element(mass_.begin(),mass_.end());}
    std::vector<SoftRegionDecision> study_full_pool(int ref_a,int ref_b) {
        std::vector<int> ranked;
        for(size_t i=0;i<active_.size();++i) if(active_[i]) ranked.push_back((int)i);
        std::stable_sort(ranked.begin(),ranked.end(),[&](int a,int b){return mass_[a]>mass_[b];});
        ranked.resize(std::min((int)ranked.size(),par_.top_k));
        std::vector<std::pair<int,int>> pairs;
        for(size_t i=0;i<ranked.size();++i) for(size_t j=i+1;j<ranked.size();++j)
            pairs.emplace_back(std::min(point_id_[ranked[i]],point_id_[ranked[j]]),std::max(point_id_[ranked[i]],point_id_[ranked[j]]));
        // All previous pairs compete again, including comparisons whose endpoint
        // has been eliminated but which still distinguish surviving regions.
        for(const auto& q:history_) pairs.emplace_back(std::min((int)q.pa,(int)q.pb),std::max((int)q.pa,(int)q.pb));
        pairs.emplace_back(std::min(ref_a,ref_b),std::max(ref_a,ref_b));
        std::sort(pairs.begin(),pairs.end());pairs.erase(std::unique(pairs.begin(),pairs.end()),pairs.end());
        const double current_phi=study_full_phi(mass_),h=entropy(mass_);
        if (!(current_phi>0)) throw std::runtime_error("nonpositive active potential");
        std::vector<SoftRegionDecision> scored;
        double best=0.,best_zero=0.;
        std::vector<double> plus(mass_.size()),minus(mass_.size());
        for(auto ab:pairs) {
            auto q=query(ab.first,ab.second);
            const auto& ua=utility(ab.first); const auto& ub=utility(ab.second);
            std::fill(plus.begin(),plus.end(),0.);
            for(int s=0;s<n_;++s) if(ua[s]>=ub[s]) plus[labels_[s]]+=weights_[s];
            double py=0.;
            for(size_t i=0;i<mass_.size();++i) {
                plus[i]=par_.theta*mass_[i]+(1-2*par_.theta)*plus[i];
                minus[i]=std::max(0.,mass_[i]-plus[i]);py+=plus[i];
            }
            double g=current_phi-study_full_phi(plus)-study_full_phi(minus);
            if(g < -1e-10*std::max(1.,current_phi)) throw std::runtime_error("negative expected gain");
            g=std::max(0.,g);
            // py*H(m|+) + (1-py)*H(m|-) expressed using joint masses.
            double ey=py>0&&py<1?-(py*std::log2(py)+(1-py)*std::log2(1-py)):0.;
            double gh=std::max(0.,h-entropy(plus)-entropy(minus)+ey);
            int gap=-1;
            for(int s=(int)history_.size()-1;s>=0;--s) if(p4_gap_same(q,history_[s])) {gap=(int)history_.size()-s-1;break;}
            double cost=(gap>=0 && gap<par_.target_gap)?(double)(par_.target_gap-gap)/par_.target_gap:0.;
            scored.push_back({q,current_phi,g,0.,0.,gh,py,cost,gap,active_count()});
            best=std::max(best,g);if(cost==0.)best_zero=std::max(best_zero,g);
        }
        return scored;
    }
    SoftRegionDecision choose() {
        if(active_count()<2 || degenerate) throw std::logic_error("choose after stop");
        std::vector<int> ranked;
        for(size_t i=0;i<active_.size();++i) if(active_[i]) ranked.push_back((int)i);
        std::stable_sort(ranked.begin(),ranked.end(),[&](int a,int b){return mass_[a]>mass_[b];});
        ranked.resize(std::min((int)ranked.size(),par_.top_k));
        std::vector<std::pair<int,int>> pairs;
        for(size_t i=0;i<ranked.size();++i) for(size_t j=i+1;j<ranked.size();++j)
            pairs.emplace_back(std::min(point_id_[ranked[i]],point_id_[ranked[j]]),std::max(point_id_[ranked[i]],point_id_[ranked[j]]));
        // All previous pairs compete again, including comparisons whose endpoint
        // has been eliminated but which still distinguish surviving regions.
        for(const auto& q:history_) pairs.emplace_back(std::min((int)q.pa,(int)q.pb),std::max((int)q.pa,(int)q.pb));
        std::sort(pairs.begin(),pairs.end());pairs.erase(std::unique(pairs.begin(),pairs.end()),pairs.end());
        const double current_phi=phi(mass_),h=entropy(mass_);
        if (!(current_phi>0)) throw std::runtime_error("nonpositive active potential");
        std::vector<SoftRegionDecision> scored;
        double best=0.,best_zero=0.;
        std::vector<double> plus(mass_.size()),minus(mass_.size());
        for(auto ab:pairs) {
            auto q=query(ab.first,ab.second);
            const auto& ua=utility(ab.first); const auto& ub=utility(ab.second);
            std::fill(plus.begin(),plus.end(),0.);
            for(int s=0;s<n_;++s) if(ua[s]>=ub[s]) plus[labels_[s]]+=weights_[s];
            double py=0.;
            for(size_t i=0;i<mass_.size();++i) {
                plus[i]=par_.theta*mass_[i]+(1-2*par_.theta)*plus[i];
                minus[i]=std::max(0.,mass_[i]-plus[i]);py+=plus[i];
            }
            double g=current_phi-phi(plus)-phi(minus);
            if(g < -1e-10*std::max(1.,current_phi)) throw std::runtime_error("negative expected gain");
            g=std::max(0.,g);
            // py*H(m|+) + (1-py)*H(m|-) expressed using joint masses.
            double ey=py>0&&py<1?-(py*std::log2(py)+(1-py)*std::log2(1-py)):0.;
            double gh=std::max(0.,h-entropy(plus)-entropy(minus)+ey);
            int gap=-1;
            for(int s=(int)history_.size()-1;s>=0;--s) if(p4_gap_same(q,history_[s])) {gap=(int)history_.size()-s-1;break;}
            double cost=(gap>=0 && gap<par_.target_gap)?(double)(par_.target_gap-gap)/par_.target_gap:0.;
            scored.push_back({q,current_phi,g,0.,0.,gh,py,cost,gap,active_count()});
            best=std::max(best,g);if(cost==0.)best_zero=std::max(best_zero,g);
        }
        // The top two active regions witness the structural progress bound,
        // even though the pool does not enumerate every real point pair.
        double beta=1-2*std::sqrt(par_.theta*(1-par_.theta));
        double witness=beta*std::sqrt(mass_[ranked[0]]*mass_[ranked[1]]);
        if(best+1e-10*std::max(1.,current_phi)<witness) throw std::runtime_error("region witness bound failed");
        if(!(best>0)) throw std::runtime_error("zero progress");
        int pick=-1;double best_score=-INFINITY,best_cost=INFINITY;
        for(size_t j=0;j<scored.size();++j) {
            const auto& x=scored[j];
            // Relative tolerance keeps a fixed, explicitly auditable gain floor.
            if(x.gain < par_.alpha*best) continue;
            double cost=par_.repetition_cost?x.cost:0.;
            double score=x.information+par_.lambda*x.gain/current_phi;
            if(cost<best_cost || (cost==best_cost && score>best_score)) {pick=(int)j;best_cost=cost;best_score=score;}
        }
        if(pick<0) throw std::runtime_error("no gain-floor candidate");
        auto out=scored[pick];out.max_gain=best;out.best_zero_cost_gain=best_zero;return out;
    }
    void observe(const SoftRegionDecision& decision,bool answer) {
        const auto& ua=utility((int)decision.query.pa);const auto& ub=utility((int)decision.query.pb);
        double total=0.;
        for(int s=0;s<n_;++s) {weights_[s]*=((ua[s]>=ub[s])==answer)?1-par_.theta:par_.theta;total+=weights_[s];}
        if(!(total>0) || !std::isfinite(total)) {degenerate=true;return;}
        for(double& x:weights_) x/=total;
        history_.push_back(decision.query);refresh();
    }
};


struct PriorityChoice {
    int pick=-1, qualified=0, band_count=0;
    double max_score=-INFINITY, required_score=0., min_cost=INFINITY;
};
inline PriorityChoice priority_pick(const std::vector<SoftRegionDecision>& pool,
    double floor, double lambda, double loss) {
    PriorityChoice out;
    for(const auto& q:pool) if(q.gain>=floor) {
        ++out.qualified;
        out.max_score=std::max(out.max_score,SCORE_ENTROPY_WEIGHT*q.information+lambda*q.gain/q.phi);
    }
    if(out.qualified==0)return out;
    out.required_score=(1.-loss)*out.max_score;
    double best_score=-INFINITY;
    for(size_t i=0;i<pool.size();++i) {
        const auto& q=pool[i];if(q.gain<floor)continue;
        double score=SCORE_ENTROPY_WEIGHT*q.information+lambda*q.gain/q.phi;
        if(score<out.required_score)continue;
        ++out.band_count;
        if(q.cost<out.min_cost || (q.cost==out.min_cost && score>best_score)) {
            out.pick=i;out.min_cost=q.cost;best_score=score;
        }
    }
    return out;
}
