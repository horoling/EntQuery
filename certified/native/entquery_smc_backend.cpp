// Isolated SMC experiment. Uniform simplex prior, fixed IID flip probability.
// Exact line-conditional updates preserve pi_t; finite mixing is NOT certified.
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include "p4_replay.hpp"
#include "soft_region_smc.hpp"
int64_t P4_DBG_ON=-1,P4_AMX_THREADS=1;
P4Prof P4_PROF;
std::mutex P4_PROF_MTX;

// Exact maximum-inner-product index: no point is discarded. Nonnegative u
// makes the coordinate-wise node maximum a valid upper bound.
class MaxTree {
    struct Node {std::vector<float> hi; int lo,end,left=-1,right=-1;};
    const std::vector<float>& C; int d; std::vector<int> order; std::vector<Node> tree;
    int build(int lo,int end) {
        int id=tree.size();tree.push_back({std::vector<float>(d,-INFINITY),lo,end});
        std::vector<float> low(d,INFINITY);
        for(int s=lo;s<end;++s)for(int j=0;j<d;++j){
            float x=C[(size_t)order[s]*d+j];tree[id].hi[j]=std::max(tree[id].hi[j],x);low[j]=std::min(low[j],x);}
        if(end-lo>24){
            int axis=0;for(int j=1;j<d;++j)if(tree[id].hi[j]-low[j]>tree[id].hi[axis]-low[axis])axis=j;
            int mid=(lo+end)/2;
            std::nth_element(order.begin()+lo,order.begin()+mid,order.begin()+end,[&](int a,int b){
                float x=C[(size_t)a*d+axis],y=C[(size_t)b*d+axis];return x==y?a<b:x<y;});
            int left=build(lo,mid),right=build(mid,end);tree[id].left=left;tree[id].right=right;
        }return id;
    }
    double dot(const double* u,int p)const{double z=0;for(int j=0;j<d;++j)z+=u[j]*(double)C[(size_t)p*d+j];return z;}
    double bound(const double* u,int node)const{double z=0;for(int j=0;j<d;++j)z+=u[j]*(double)tree[node].hi[j];return z;}
    void visit(const double* u,int node,int& best,double& value)const{
        const auto& q=tree[node];
        if(q.left<0){for(int s=q.lo;s<q.end;++s){int p=order[s];double z=dot(u,p);if(z>value||(z==value&&p<best)){value=z;best=p;}}return;}
        double a=bound(u,q.left),b=bound(u,q.right);int first=q.left,second=q.right;
        if(b>a){std::swap(a,b);std::swap(first,second);}
        if(a>=value)visit(u,first,best,value);if(b>=value)visit(u,second,best,value);
    }
public:
    MaxTree(const std::vector<float>& c,int dimension):C(c),d(dimension){order.resize(C.size()/d);std::iota(order.begin(),order.end(),0);build(0,order.size());}
    int label(const double* u,int previous=0)const{int best=previous;double value=dot(u,best);visit(u,0,best,value);return best;}
};

struct Answer {std::vector<double> w;bool plus;};
struct FullQuestion {int a,b;double gain=0,information=0,p_plus=0;int gap=-1;double cost=0;};
struct LineWorkspace {
    std::vector<double> v,a,b,left,right,probability,powers;
    std::vector<int> count;
    std::vector<std::pair<double,int>> cuts;
    LineWorkspace(int d,int history,double ratio):v(d),a(history),b(history),powers(history+1){
        left.reserve(history+1);right.reserve(history+1);probability.reserve(history+1);
        count.reserve(history+1);cuts.reserve(history);
        for(int i=0;i<=history;++i)powers[i]=std::pow(ratio,i);
    }
};
static double potential(const std::vector<double>& m){double sum=0,out=0;for(double x:m){double r=std::sqrt(std::max(0.,x));out+=sum*r;sum+=r;}return out;}
static double entropy(const std::vector<double>& m){double out=0;for(double x:m)if(x>0)out-=x*std::log2(x);return out;}
static uint32_t crc32_zlib(const std::string& s){uint32_t crc=0xffffffffu;for(unsigned char c:s){crc^=c;for(int j=0;j<8;++j)crc=(crc>>1)^(0xedb88320u&(0u-(crc&1u)));}return ~crc;}

class Sampler {
public:
    int d,n,k,banks,bank_n,sweeps,stop_sweeps;double theta,ess_fraction; SoftRegionParams params_; bool needs_reseed=false;
    std::vector<float> C;std::vector<double> P,weights;std::vector<int32_t> labels;
    std::vector<Answer> answers;std::vector<std::mt19937_64> rngs;
    std::vector<P4GapQuery> history;
    std::unique_ptr<SoftRegionState> selector;std::unique_ptr<MaxTree> index;
    double move_seconds=0,relabel_seconds=0,resample_seconds=0,min_ess=INFINITY;
    int resampled_banks=0;size_t line_steps=0;bool fixed=false;
    Sampler(const std::string& name,const std::string& path,int trial,int size,int steps,int final_steps,bool fixed_mode=false)
        :n(size),banks(5),bank_n(size/5),sweeps(steps),stop_sweeps(final_steps),theta(.05),ess_fraction(.5),fixed(fixed_mode){
        auto envnum=[](const char* name,double fallback){const char* v=std::getenv(name);return v?std::stod(v):fallback;};
        theta=envnum("ENTQUERY_THETA",.05);params_.theta=theta;
        params_.lambda=envnum("ENTQUERY_LAMBDA",2);params_.alpha=envnum("ENTQUERY_ALPHA",.5);
        params_.top_k=(int)envnum("ENTQUERY_TOPK",32);int gap=(int)envnum("ENTQUERY_GAP",2);
        if(!(theta>=0&&theta<.5)||params_.lambda<0||gap<0)throw std::runtime_error("invalid study parameter");
        params_.target_gap=std::max(1,gap);params_.repetition_cost=gap>0;
        if(n%banks||n<5)throw std::runtime_error("particle count must be divisible by five");
        std::ifstream file(path);file>>k>>d;if(!file||k<2||d<2)throw std::runtime_error("bad data header");
        C.resize((size_t)k*d);for(float& x:C)file>>x;if(!file)throw std::runtime_error("bad data values");
        uint64_t tag=crc32_zlib(name)&0x7fffffff;
        const char* cache=std::getenv("ENTQUERY_SMC_PRIOR_CACHE");bool loaded=false;
        if(cache){
            std::ifstream f(cache,std::ios::binary);
            if(f){uint64_t header[6]={};f.read((char*)header,sizeof(header));
                if(header[0]!=0x534d435052494f31ull||header[1]!=(uint64_t)k||header[2]!=(uint64_t)d||header[3]!=(uint64_t)n||header[4]!=(uint64_t)trial||header[5]!=tag)throw std::runtime_error("prior cache header mismatch");
                std::vector<float> check(C.size());f.read((char*)check.data(),check.size()*sizeof(float));if(check!=C)throw std::runtime_error("prior cache input mismatch");
                P.resize((size_t)n*d);labels.resize(n);f.read((char*)P.data(),P.size()*sizeof(double));f.read((char*)labels.data(),labels.size()*sizeof(int32_t));
                if(!f)throw std::runtime_error("truncated prior cache");loaded=true;}
        }
        if(!loaded){GeneratorNp prior({42,777,(uint64_t)trial,tag});p4_init_particles(C.data(),k,d,n,prior,P,labels);
            if(cache){std::ofstream f(cache,std::ios::binary);uint64_t header[6]={0x534d435052494f31ull,(uint64_t)k,(uint64_t)d,(uint64_t)n,(uint64_t)trial,tag};
                f.write((char*)header,sizeof(header));f.write((char*)C.data(),C.size()*sizeof(float));f.write((char*)P.data(),P.size()*sizeof(double));f.write((char*)labels.data(),labels.size()*sizeof(int32_t));if(!f)throw std::runtime_error("cannot save prior cache");}}
        weights.assign(n,1./n);min_ess=bank_n;
        for(int b=0;b<banks;++b)rngs.emplace_back(0x534d435full+tag+104729ull*trial+1000000007ull*b);
        selector=std::make_unique<SoftRegionState>(C,d,P,labels,params_);
        index=std::make_unique<MaxTree>(C,d);
    }
    double uniform(std::mt19937_64& rng){return (double(rng()>>11)+.5)*0x1.0p-53;}
    double projection(const double* x,const std::vector<double>& w){double v=0;for(int j=0;j<d;++j)v+=x[j]*w[j];return v;}
    void line_move(double* x,std::mt19937_64& rng,LineWorkspace& workspace){
        std::normal_distribution<double> normal;
        auto& v=workspace.v;double mean=0;
        for(double& z:v){z=normal(rng);mean+=z;}mean/=d;
        double sum=0,norm=0;for(int j=0;j<d-1;++j){v[j]-=mean;sum+=v[j];}v[d-1]=-sum;
        for(double z:v)norm+=z*z;norm=std::sqrt(norm);for(double& z:v)z/=norm;
        double lo=-INFINITY,hi=INFINITY;
        for(int j=0;j<d;++j){if(v[j]>0)lo=std::max(lo,-x[j]/v[j]);else if(v[j]<0)hi=std::min(hi,-x[j]/v[j]);}
        if(!(hi>lo&&std::isfinite(lo)&&std::isfinite(hi)))throw std::runtime_error("invalid simplex chord");
        auto& cuts=workspace.cuts;cuts.clear();auto& a=workspace.a;auto& b=workspace.b;
        for(size_t s=0;s<answers.size();++s){a[s]=projection(x,answers[s].w);b[s]=projection(v.data(),answers[s].w);
            if(b[s]!=0){double z=-a[s]/b[s];if(z>lo&&z<hi)cuts.emplace_back(z,s);}}
        std::sort(cuts.begin(),cuts.end());
        double first=cuts.empty()?hi:cuts[0].first,mid=lo+(first-lo)*.5;int errors=0;
        for(size_t s=0;s<answers.size();++s)errors+=((a[s]+mid*b[s]>=0)!=answers[s].plus);
        auto& left=workspace.left;auto& right=workspace.right;auto& count=workspace.count;
        left.clear();right.clear();count.clear();double previous=lo;
        for(const auto& cut:cuts){
            if(cut.first>previous){left.push_back(previous);right.push_back(cut.first);count.push_back(errors);}
            bool before_plus=b[cut.second]<0;
            errors+=before_plus==answers[cut.second].plus?1:-1;previous=cut.first;
        }
        if(hi>previous){left.push_back(previous);right.push_back(hi);count.push_back(errors);}
        int least=*std::min_element(count.begin(),count.end());if(theta==0&&least!=0)throw std::runtime_error("infeasible clean particle");auto& probability=workspace.probability;probability.resize(count.size());double total=0;
        for(size_t s=0;s<count.size();++s){probability[s]=(right[s]-left[s])*workspace.powers[count[s]-least];total+=probability[s];}
        double target=uniform(rng)*total;size_t chosen=probability.size()-1;
        for(size_t s=0;s<probability.size();++s){if(target<probability[s]){chosen=s;break;}target-=probability[s];}
        double distance=left[chosen]+uniform(rng)*(right[chosen]-left[chosen]);double s=0;
        for(int j=0;j<d;++j){x[j]+=distance*v[j];if(x[j]<-1e-10)throw std::runtime_error("sample left simplex");x[j]=std::max(0.,x[j]);s+=x[j];}
        for(int j=0;j<d;++j)x[j]/=s;++line_steps;
    }
    void resample_bank(int bank,int steps){
        int start=bank*bank_n;auto& rng=rngs[bank];std::vector<double> copy((size_t)bank_n*d);std::vector<int32_t> old_label(bank_n);
        double t=p4_now(),u=uniform(rng)/bank_n,cumulative=weights[start]*banks;int source=0;
        for(int s=0;s<bank_n;++s){double target=u+(double)s/bank_n;while(source+1<bank_n&&target>cumulative)cumulative+=weights[start+(++source)]*banks;
            std::copy_n(P.data()+(size_t)(start+source)*d,d,copy.data()+(size_t)s*d);old_label[s]=labels[start+source];}
        std::copy(copy.begin(),copy.end(),P.begin()+(size_t)start*d);resample_seconds+=p4_now()-t;
        LineWorkspace workspace(d,answers.size(),theta/(1-theta));
        t=p4_now();for(int s=start;s<start+bank_n;++s)for(int j=0;j<steps;++j)line_move(P.data()+(size_t)s*d,rng,workspace);move_seconds+=p4_now()-t;
        t=p4_now();for(int s=0;s<bank_n;++s){labels[start+s]=index->label(P.data()+(size_t)(start+s)*d,old_label[s]);weights[start+s]=1./n;}
        relabel_seconds+=p4_now()-t;++resampled_banks;
    }
    std::vector<double> mass()const{std::vector<double> m(k,0);for(int s=0;s<n;++s)m[labels[s]]+=weights[s];return m;}
    std::pair<int,double> map()const{auto m=mass();int i=std::max_element(m.begin(),m.end())-m.begin();return {i,m[i]};}
    double bank_min(int winner)const{double out=1;for(int b=0;b<banks;++b){double total=0;for(int s=b*bank_n;s<(b+1)*bank_n;++s)if(labels[s]==winner)total+=weights[s]*banks;out=std::min(out,total);}return out;}
    double ess(int bank)const{double sum=0,ss=0;for(int s=bank*bank_n;s<(bank+1)*bank_n;++s){sum+=weights[s];ss+=weights[s]*weights[s];}return sum*sum/ss;}
    double min_bank_ess()const{if(needs_reseed)return 0.;double x=INFINITY;for(int b=0;b<banks;++b)x=std::min(x,ess(b));return x;}
    FullQuestion prepare(int a,int b){
        if(a>b)std::swap(a,b);std::vector<double> w(d);for(int j=0;j<d;++j)w[j]=(double)C[(size_t)a*d+j]-(double)C[(size_t)b*d+j];
        auto m=mass();std::vector<double> plus(k,0),minus(k,0);
        for(int s=0;s<n;++s)if(projection(P.data()+(size_t)s*d,w)>=0)plus[labels[s]]+=weights[s];
        double py=0;for(int i=0;i<k;++i){plus[i]=theta*m[i]+(1-2*theta)*plus[i];minus[i]=std::max(0.,m[i]-plus[i]);py+=plus[i];}
        double phi=potential(m),gain=std::max(0.,phi-potential(plus)-potential(minus));
        double binary_h=py>0&&py<1?-py*std::log2(py)-(1-py)*std::log2(1-py):0;
        auto q=p4_gap_query(w,0,a,b);int gap=-1;for(int s=history.size()-1;s>=0;--s)if(p4_gap_same(q,history[s])){gap=history.size()-s-1;break;}
        return {a,b,gain,std::max(0.,entropy(m)-entropy(plus)-entropy(minus)+binary_h),py,gap,params_.repetition_cost&&0<=gap&&gap<params_.target_gap?(double)(params_.target_gap-gap)/params_.target_gap:0.};
    }

    int credit_n=0,credit_r=0,credit_pending_a=-1,credit_pending_b=-1;
    bool credit_repair=false,credit_override=false;
    double credit_hard_estimate=0,credit_chosen_estimate=0;
    int credit_cap_hits=0,credit_evaluations=0,credit_model_atoms=0,credit_model_labels=0;
    int credit_hard_a=-1,credit_hard_b=-1;
    double credit_floor=0,credit_gain=0;
    void credit_details(){
        std::cout<<"{\"N_before\":"<<credit_n<<",\"R_before\":"<<credit_r
          <<",\"balance\":"<<.1*credit_n-credit_r<<",\"mode\":"<<CREDIT_MODE
          <<",\"repair\":"<<(credit_repair?"true":"false")
          <<",\"changed_from_hard\":"<<(credit_override?"true":"false")
          <<",\"hard_pair\":["<<credit_hard_a<<","<<credit_hard_b<<"]"
          <<",\"hard_estimated_Q\":"<<credit_hard_estimate<<",\"chosen_estimated_Q\":"<<credit_chosen_estimate
          <<",\"simulation_caps\":"<<credit_cap_hits<<",\"simulations\":"<<credit_evaluations
          <<",\"model_atoms\":"<<credit_model_atoms<<",\"model_labels\":"<<credit_model_labels
          <<",\"floor\":"<<credit_floor<<",\"chosen_gain\":"<<credit_gain<<"}"<<std::endl;
    }

    // Rollouts use a frozen weighted-particle proxy. They NEVER certify returns.
    int credit_rollout(const std::vector<SoftRegionDecision>& pool,int hard,int reference,double phi){
        const int atoms=128,reps=8,depth=48,mq=pool.size();
        std::vector<int> src(atoms),lab(atoms),ids;double cumulative=weights[0];int cursor=0;
        for(int s=0;s<atoms;++s){double target=(s+.5)/atoms;
            while(cursor+1<n&&cumulative<target)cumulative+=weights[++cursor];
            src[s]=cursor;int label=labels[cursor];auto it=std::find(ids.begin(),ids.end(),label);
            if(it==ids.end()){lab[s]=ids.size();ids.push_back(label);}else lab[s]=it-ids.begin();}
        int nc=ids.size();credit_model_atoms=atoms;credit_model_labels=nc;
        std::vector<std::vector<unsigned char>> sign(mq,std::vector<unsigned char>(atoms));
        std::vector<std::vector<bool>> equivalent(mq,std::vector<bool>(mq));
        for(int q=0;q<mq;++q){for(int s=0;s<atoms;++s)
            sign[q][s]=projection(P.data()+(size_t)src[s]*d,pool[q].query.w)>=0;
            for(int j=0;j<mq;++j)equivalent[q][j]=p4_gap_same(pool[q].query,pool[j].query);}
        std::vector<double> initial(atoms,1./atoms),score(mq),gain(mq),prob(mq),mass(nc),plus(nc),minus(nc);
        auto stats=[&](const std::vector<double>& w){
            std::fill(mass.begin(),mass.end(),0.);for(int s=0;s<atoms;++s)mass[lab[s]]+=w[s];
            double ph=potential(mass),h=entropy(mass);
            for(int q=0;q<mq;++q){std::fill(plus.begin(),plus.end(),0.);
                for(int s=0;s<atoms;++s)plus[lab[s]]+=w[s]*(sign[q][s]?1-theta:theta);
                double py=0;for(int i=0;i<nc;++i){minus[i]=std::max(0.,mass[i]-plus[i]);py+=plus[i];}
                prob[q]=py;gain[q]=std::max(0.,ph-potential(plus)-potential(minus));
                double hb=py>0&&py<1?-py*std::log2(py)-(1-py)*std::log2(1-py):0;
                score[q]=std::max(0.,h-entropy(plus)-entropy(minus)+hb)+(ph>1e-15?params_.lambda*gain[q]/ph:0.);}
            int a=std::max_element(mass.begin(),mass.end())-mass.begin(),b=a==0?1:0;
            if(nc>1)for(int i=0;i<nc;++i)if(i!=a&&mass[i]>mass[b])b=i;
            int ref=reference;
            if(nc>1)for(int q=0;q<mq;++q){int x=pool[q].query.pa,y=pool[q].query.pb;
                if((x==ids[a]&&y==ids[b])||(x==ids[b]&&y==ids[a])){ref=q;break;}}
            return std::make_pair(mass[a],gain[ref]);
        };
        auto advance=[&](std::vector<double>& w,int q,bool y){double z=0;
            for(int s=0;s<atoms;++s){w[s]*=(bool(sign[q][s])==y)?1-theta:theta;z+=w[s];}
            for(double& x:w)x/=z;};
        auto hard_pick=[&](int last,int t,int r,double floor){
            int best=-1;double value=-INFINITY;
            for(int pass=0;pass<2&&best<0;++pass)for(int q=0;q<mq;++q){
                bool repeat=last>=0&&equivalent[q][last];
                if(repeat&&10*(r+1)>t+1)continue;
                if(pass==0&&gain[q]+1e-14<floor)continue;
                if(score[q]>value){best=q;value=score[q];}}
            return best;
        };
        std::vector<int> actions{hard,reference};
        std::vector<int> order(mq);std::iota(order.begin(),order.end(),0);
        std::stable_sort(order.begin(),order.end(),[&](int a,int b){return pool[a].information+params_.lambda*pool[a].gain/phi>pool[b].information+params_.lambda*pool[b].gain/phi;});
        for(int j=0;j<std::min(4,mq);++j)actions.push_back(order[j]);
        // Bounded borrowing: R <= floor(.1 t)+1 at every prefix.
        std::vector<int> unique;
        for(int q:actions)if(credit_r+(pool[q].gap==0)<=(credit_n+1)/10+1&&std::find(unique.begin(),unique.end(),q)==unique.end())unique.push_back(q);
        std::mt19937_64 planner(0x637265646974ULL+1000003ULL*history.size()+97ULL*n+13ULL*k);
        std::vector<double> uniforms(reps);std::vector<std::vector<bool>> flips(reps,std::vector<bool>(depth));
        for(int s=0;s<reps;++s){uniforms[s]=uniform(planner);for(int h=0;h<depth;++h)flips[s][h]=uniform(planner)<theta;}
        int chosen=hard;double bestcost=INFINITY;
        for(int action:unique){
            stats(initial);double py=prob[action];double expected=1.;
            for(int y=0;y<2;++y){double subtotal=0;std::vector<double> posterior=initial;advance(posterior,action,y);
                for(int s=0;s<reps;++s){++credit_evaluations;double cum=0;int truth=atoms-1;
                    for(int j=0;j<atoms;++j){cum+=posterior[j];if(cum>=uniforms[s]){truth=j;break;}}
                    auto w=posterior;int last=action,t=credit_n+1,r=credit_r+(pool[action].gap==0);bool stopped=false;
                    for(int h=0;h<depth;++h){auto status=stats(w);
                        if(status.first>=.995&&10*r<=t){subtotal+=h;stopped=true;break;}
                        int q=hard_pick(last,t,r,.5*status.second);
                        if(q<0)break;
                        bool answer=bool(sign[q][truth])!=bool(flips[s][h]);r+=equivalent[q][last];++t;
                        advance(w,q,answer);last=q;
                    }
                    if(!stopped){++credit_cap_hits;subtotal+=depth+std::max(0,10*r-t)+120;}
                }
                expected+=(y?py:1-py)*subtotal/reps;
            }
            if(action==hard)credit_hard_estimate=expected;
            if(expected<bestcost-1e-10){bestcost=expected;chosen=action;}
        }
        credit_chosen_estimate=bestcost;return chosen;
    }

    std::pair<FullQuestion,std::string> choose(){
        auto m=mass();std::vector<int> rank(k);std::iota(rank.begin(),rank.end(),0);
        std::partial_sort(rank.begin(),rank.begin()+2,rank.end(),[&](int a,int b){return m[a]==m[b]?a<b:m[a]>m[b];});
        auto ref=prepare(rank[0],rank[1]);double phi=std::max(1e-15,potential(m));
        std::vector<SoftRegionDecision> pool;
        if(potential(m)>1e-14)pool=selector->study_full_pool(ref.a,ref.b);
        else {
            std::vector<double>w(d);for(int j=0;j<d;++j)w[j]=(double)C[(size_t)ref.a*d+j]-C[(size_t)ref.b*d+j];
            auto predicate=p4_gap_query(w,0,ref.a,ref.b);
            pool.push_back({predicate,phi,ref.gain,0,0,ref.information,ref.p_plus,ref.cost,ref.gap,selector->active_count()});
        }
        bool has_nonrepeat=false;for(const auto& q:pool)has_nonrepeat|=q.gap!=0;
        if(!has_nonrepeat){
            for(int a=0;a<k&&!has_nonrepeat;++a)for(int b=a+1;b<k;++b){
                std::vector<double>w(d);double scale=0;for(int j=0;j<d;++j){w[j]=(double)C[(size_t)a*d+j]-C[(size_t)b*d+j];scale=std::max(scale,std::abs(w[j]));}
                if(!(scale>0))continue;auto predicate=p4_gap_query(w,0,a,b);
                if(!history.empty()&&p4_gap_same(predicate,history.back()))continue;
                auto f=prepare(a,b);pool.push_back({predicate,phi,f.gain,0,0,f.information,f.p_plus,f.cost,f.gap,selector->active_count()});has_nonrepeat=true;break;
            }
        }
        if(!has_nonrepeat)throw std::runtime_error("no semantic alternative: strict terminal problem needs feasibility handling");
        credit_floor=params_.alpha*ref.gain;credit_cap_hits=credit_evaluations=0;
        credit_hard_estimate=credit_chosen_estimate=0;credit_override=false;
        auto sc=[&](int i){return pool[i].information+params_.lambda*pool[i].gain/phi;};
        auto pick=[&](bool nonrepeat,bool floor,bool lexical){int best=-1;double value=-INFINITY,cost=INFINITY;
            for(int i=0;i<(int)pool.size();++i){const auto& q=pool[i];if(nonrepeat&&q.gap==0)continue;
                if(floor&&q.gain<credit_floor)continue;double s=sc(i),c=lexical?q.cost:0;
                if(c<cost||(c==cost&&s>value)){best=i;cost=c;value=s;}}return best;};
        int hard=pick(false,true,false);
        if(hard<0)hard=pick(false,false,false);
        if(pool[hard].gap==0&&10*(credit_r+1)>credit_n+1){hard=pick(true,true,false);if(hard<0)hard=pick(true,false,false);}
        credit_hard_a=pool[hard].query.pa;credit_hard_b=pool[hard].query.pb;
        if(credit_n>=60||(10*credit_r>credit_n&&bank_min(rank[0])>=.995))credit_repair=true;
        FullQuestion selected;
        if(credit_repair){
            if(credit_pending_a>=0){selected=prepare(credit_pending_a,credit_pending_b);credit_pending_a=-1;}
            else if(10*credit_r>credit_n){int q=pick(true,false,false);selected=prepare(pool[q].query.pa,pool[q].query.pb);}
            else if(ref.gap!=0)selected=ref;
            else {credit_pending_a=ref.a;credit_pending_b=ref.b;int q=pick(true,false,false);selected=prepare(pool[q].query.pa,pool[q].query.pb);}
            if(selected.gap==0)throw std::runtime_error("nonrepeat continuation violated");
        }else{
            int selected_id=hard;
            if(CREDIT_MODE==0){selected_id=pick(false,true,true);if(selected_id<0)selected_id=hard;}
            if(CREDIT_MODE==2){
                int ri=-1;for(int i=0;i<(int)pool.size();++i)if(pool[i].query.pa==ref.a&&pool[i].query.pb==ref.b){ri=i;break;}
                if(ri<0)throw std::runtime_error("missing reference in planning pool");
                selected_id=credit_rollout(pool,hard,ri,phi);
            }
            selected=prepare(pool[selected_id].query.pa,pool[selected_id].query.pb);
        }
        credit_override=selected.a!=credit_hard_a||selected.b!=credit_hard_b;credit_gain=selected.gain;
        if(CREDIT_MODE==1&&10*(credit_r+(selected.gap==0))>credit_n+1)throw std::runtime_error("hard prefix violation");
        if(CREDIT_MODE==2&&credit_r+(selected.gap==0)>(credit_n+1)/10+1)throw std::runtime_error("one-loan violation");
        return {selected,credit_repair?"terminal_nonrepeat_completion":CREDIT_MODE==0?"current_priority":CREDIT_MODE==1?"dynamic_hard_credit":"hard_continuation_rollout_one_loan"};
    }
    void observe(int a,int b,bool plus){
        std::vector<double> w(d);for(int j=0;j<d;++j)w[j]=(double)C[(size_t)a*d+j]-(double)C[(size_t)b*d+j];
        SoftRegionDecision q;q.query=p4_gap_query(w,0,a,b);
        ++credit_n;credit_r+=!history.empty()&&p4_gap_same(q.query,history.back());
        selector->observe(q,plus);history.push_back(q.query);answers.push_back({w,plus});
        for(int bank=0;bank<banks;++bank){double total=0;for(int s=bank*bank_n;s<(bank+1)*bank_n;++s){weights[s]*=((projection(P.data()+(size_t)s*d,w)>=0)==plus)?1-theta:theta;total+=weights[s];}
            if(!(total>0)){if(theta!=0)throw std::runtime_error("zero bank mass");needs_reseed=true;continue;}
            for(int s=bank*bank_n;s<(bank+1)*bank_n;++s)weights[s]/=total*banks;min_ess=std::min(min_ess,ess(bank));}
        if(needs_reseed)return;
        bool near_stop=map().second>=.98,changed=false;
        if(!fixed)for(int b0=0;b0<banks;++b0)if(near_stop||ess(b0)<ess_fraction*bank_n){resample_bank(b0,near_stop?stop_sweeps:sweeps);changed=true;}
        // Per-bank normalization avoids an early-random bank gaining all weight.
        // Averaging banks is a numerical estimator, not a posterior certificate.
        selector->smc_import(labels,weights,changed);
    }
    void print_state(){auto p=map();auto m=mass();std::cout<<"{\"winner\":"<<p.first<<",\"posterior\":"<<p.second<<",\"bank_min\":"<<bank_min(p.first)
        <<",\"needs_reseed\":"<<(needs_reseed?"true":"false")<<",\"min_bank_ess\":"<<min_bank_ess()<<",\"min_pre_resample_ess\":"<<min_ess
        <<",\"resampled_banks\":"<<resampled_banks<<",\"line_steps\":"<<line_steps
        <<",\"move_seconds\":"<<move_seconds<<",\"relabel_seconds\":"<<relabel_seconds<<",\"resample_seconds\":"<<resample_seconds<<",\"mass\":[";
        bool first=true;for(int i=0;i<k;++i)if(m[i]>0){if(!first)std::cout<<',';first=false;std::cout<<'['<<i<<','<<m[i]<<']';}std::cout<<"]}"<<std::endl;}
    void audit_labels(int count){int errors=0,checked=std::min(n,count);double max_simplex=0,min_coordinate=1;for(int z=0;z<checked;++z){int s=(int)((int64_t)z*n/checked);int best=0;double value=-INFINITY,total=0;for(int j=0;j<d;++j){total+=P[(size_t)s*d+j];min_coordinate=std::min(min_coordinate,P[(size_t)s*d+j]);}
        max_simplex=std::max(max_simplex,std::abs(total-1));for(int p=0;p<k;++p){double v=0;for(int j=0;j<d;++j)v+=P[(size_t)s*d+j]*(double)C[(size_t)p*d+j];if(v>value){value=v;best=p;}}
        errors+=best!=labels[s];}std::cout<<"{\"label_errors\":"<<errors<<",\"checked\":"<<std::min(n,count)<<",\"max_simplex_error\":"<<max_simplex<<",\"min_coordinate\":"<<min_coordinate<<"}"<<std::endl;}
};

int main(int argc,char** argv){try{
    if(argc<6)throw std::runtime_error("usage: smc_server dataset C trial M [sweeps=8] [stop_sweeps=16] [fixed=0]");
    double t=p4_now();Sampler sampler(argv[1],argv[2],std::stoi(argv[3]),std::stoi(argv[4]),argc>5?std::stoi(argv[5]):8,argc>6?std::stoi(argv[6]):16,argc>7?std::stoi(argv[7]):false);
    std::cout<<std::setprecision(17)<<"{\"ready\":true,\"seconds\":"<<p4_now()-t<<"}"<<std::endl;
    std::string command;while(std::cin>>command){
        if(command=="quit")return 0;
        if(command=="credit_details")sampler.credit_details();
        else if(command=="activity")sampler.selector->study_activity(std::cout);
        else if(command=="state")sampler.print_state();
        else if(command=="choose"){t=p4_now();auto selected=sampler.choose();auto q=selected.first;
            std::cout<<"{\"pa\":"<<q.a<<",\"pb\":"<<q.b<<",\"gain\":"<<q.gain<<",\"information\":"<<q.information<<",\"p_plus\":"<<q.p_plus<<",\"gap\":"<<q.gap<<",\"reason\":\""<<selected.second<<"\",\"seconds\":"<<p4_now()-t<<"}"<<std::endl;}
        else if(command=="observe"){int a,b,y;std::cin>>a>>b>>y;if(!std::cin||a<0||a>=sampler.k||b<0||b>=sampler.k||a==b||(y!=0&&y!=1))throw std::runtime_error("invalid observation");
            t=p4_now();sampler.observe(a,b,y);std::cout<<"{\"observed\":true,\"seconds\":"<<p4_now()-t<<"}"<<std::endl;}
        else if(command=="reseed"){
            if(sampler.theta!=0)throw std::runtime_error("reseed only for clean support recovery");
            std::vector<double> u(sampler.d);for(double& v:u)std::cin>>v;
            for(int s=0;s<sampler.n;++s){std::copy(u.begin(),u.end(),sampler.P.begin()+(size_t)s*sampler.d);sampler.weights[s]=1./sampler.n;sampler.labels[s]=sampler.index->label(u.data());}
            sampler.needs_reseed=false;for(int b=0;b<sampler.banks;++b)sampler.resample_bank(b,16);
            sampler.selector->degenerate=false;sampler.selector->smc_sync_history(sampler.history);sampler.selector->smc_import(sampler.labels,sampler.weights,true);
            std::cout<<"{\"reseeded\":true}"<<std::endl;
        }
        else if(command=="forced"){
            int a,b;std::cin>>a>>b;auto q=sampler.prepare(a,b);
            std::cout<<"{\"pa\":"<<q.a<<",\"pb\":"<<q.b<<",\"gain\":"<<q.gain<<",\"p_plus\":"<<q.p_plus<<",\"gap\":"<<q.gap<<",\"reason\":\"clean_coverage_witness\"}"<<std::endl;
        }
        else if(command=="refresh"){int steps;std::cin>>steps;for(int bank=0;bank<sampler.banks;++bank)sampler.resample_bank(bank,steps);sampler.selector->smc_import(sampler.labels,sampler.weights,true);std::cout<<"{\"refreshed\":true}"<<std::endl;}
        else if(command=="prepare"){int a,b;std::cin>>a>>b;auto q=sampler.prepare(a,b);std::cout<<"{\"p_plus\":"<<q.p_plus<<",\"gain\":"<<q.gain<<"}"<<std::endl;}
        else if(command=="audit"){int count;std::cin>>count;sampler.audit_labels(count);}
        else throw std::runtime_error("unknown command");
    }return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}}
