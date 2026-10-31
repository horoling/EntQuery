// Fresh fixed-history audit. Accepted preferences are IID from the continuous
// posterior in the ideal-arithmetic model. No SMC particles are used.
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include "max_tree.hpp"

struct Group {std::vector<double> w;int majority,margin;};
int main(int argc,char** argv){try{
    if(argc!=7&&argc!=8)throw std::runtime_error("usage: audit C history stages seconds seed max_proposals [--interactive]");
    bool interactive=argc==8;
    if(interactive&&std::string(argv[7])!="--interactive")throw std::runtime_error("unknown mode");
    auto start=std::chrono::steady_clock::now();
    auto elapsed=[&](){return std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();};
    double limit=std::stod(argv[4]);uint64_t seed=std::stoull(argv[5]),max_proposals=std::stoull(argv[6]);
    std::ifstream data(argv[1]);int k,d;data>>k>>d;if(!data||k<2||d<2)throw std::runtime_error("bad data");
    std::vector<float>C((size_t)k*d);for(float& value:C)data>>value;if(!data)throw std::runtime_error("truncated data");
    std::ifstream history(argv[2]);int t,candidate,extra_lower,ngroups;double theta;
    history>>t>>candidate>>theta>>extra_lower>>ngroups;
    if(!history||!(0<theta&&theta<.5)||candidate<0||candidate>=k||extra_lower<0)throw std::runtime_error("bad history header");
    std::vector<Group> groups;int votes=0;
    for(int i=0;i<ngroups;++i){int a,b,plus,minus;history>>a>>b>>plus>>minus;
        if(!history||a<0||a>=k||b<0||b>=k||a==b||plus<0||minus<0)throw std::runtime_error("bad group");
        votes+=plus+minus;if(plus==minus)continue;
        std::vector<double>w(d);for(int j=0;j<d;++j)w[j]=(double)C[(size_t)a*d+j]-(double)C[(size_t)b*d+j];
        groups.push_back({w,plus>minus,std::abs(plus-minus)});
    }
    if(votes!=t)throw std::runtime_error("vote count mismatch");
    std::ifstream stages(argv[3]);int count;stages>>count;std::vector<int> sizes(count),cutoffs(count);
    for(int i=0;i<count;++i)stages>>sizes[i]>>cutoffs[i];
    if(!stages||count<1)throw std::runtime_error("bad stage file");
    for(int i=0;i<count;++i)if(sizes[i]<=0||(i&&sizes[i]<=sizes[i-1])||cutoffs[i]<0||cutoffs[i]>sizes[i])throw std::runtime_error("invalid stage");
    MaxTree index(C,d);std::mt19937_64 generator(seed);
    auto uniform=[&](){double value;do{value=double(generator()>>11)*0x1.0p-53;}while(value==0);return value;};
    double log_r=std::log(theta/(1-theta));std::vector<double> u(d);
    uint64_t attempts=0,predicates=0;int accepted=0,outside=0,stage=0;bool certified=false;
    std::vector<std::pair<int,int>> checkpoints;
    // Interactive advances retain the SAME RNG, accepted prefix and fixed
    // checkpoints. Pausing consumes no extra statistical tests or audit calls.
    auto advance=[&](double seconds){
      if(!std::isfinite(seconds)||seconds<0)throw std::runtime_error("invalid compute budget");
      double begin=elapsed();uint64_t begin_attempts=attempts;
      while(!certified&&attempts<max_proposals&&stage<count){
        if(((attempts-begin_attempts)&4095)==0&&elapsed()-begin>=seconds)break;
        ++attempts;double sum=0;for(double& x:u){x=-std::log(uniform());sum+=x;}for(double& x:u)x/=sum;
        int allowed=extra_lower+(int)std::floor(std::log(uniform())/log_r),errors=0;
        bool rejected=false;
        for(const auto& group:groups){double value=0;for(int j=0;j<d;++j)value+=u[j]*group.w[j];++predicates;
            if((value>=0)!=bool(group.majority))errors+=group.margin;
            if(errors>allowed){rejected=true;break;}}
        if(rejected)continue;
        if(errors<extra_lower)throw std::runtime_error("violated certified envelope lower bound");
        ++accepted;outside+=index.label(u.data(),candidate)!=candidate;
        if(accepted==sizes[stage]){
            checkpoints.push_back({accepted,outside});
            certified=outside<=cutoffs[stage];++stage;
        }
      }
    };
    auto print=[&](double seconds){
    const char* status=certified?"certified":stage==count?"stages_exhausted":attempts>=max_proposals?"proposal_budget_exhausted":"compute_budget_exhausted";
    std::cout<<std::setprecision(17)<<"{\"certified\":"<<(certified?"true":"false")
        <<",\"candidate\":"<<candidate<<",\"accepted\":"<<accepted<<",\"outside\":"<<outside
        <<",\"attempts\":"<<attempts<<",\"predicate_evaluations\":"<<predicates
        <<",\"extra_error_lower\":"<<extra_lower<<",\"seconds\":"<<elapsed()<<",\"checkpoints\":[";
    for(size_t i=0;i<checkpoints.size();++i){if(i)std::cout<<',';std::cout<<'['<<checkpoints[i].first<<','<<checkpoints[i].second<<']';}
    std::cout<<"],\"time_limit\":"<<seconds<<",\"seed\":"<<seed<<",\"status\":\""<<status<<"\"}"<<std::endl;
    };
    if(!interactive){advance(std::max(0.,limit-elapsed()));print(limit);}
    else{
        std::cout<<std::setprecision(17)<<"{\"ready\":true,\"candidate\":"<<candidate<<",\"seed\":"<<seed<<"}"<<std::endl;
        std::string command;
        while(std::cin>>command){
            if(command=="quit")break;
            if(command!="advance")throw std::runtime_error("unknown audit command");
            double seconds;if(!(std::cin>>seconds))throw std::runtime_error("missing compute budget");
            advance(seconds);print(seconds);
        }
    }
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}}
