// Experimental exact rational geometry in dimensions <= 6. No production use.
// Outward-rounded intervals can certify positive signs; ambiguous signs use GMP.
// Other floating point controls queue order and wall-clock budgets only.
#include <gmpxx.h>
#include <algorithm>
#include <array>
#include <bitset>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <queue>
#include <set>
#include <stdexcept>
#include <vector>
using Q=mpq_class;using Z=mpz_class;using Mask=std::bitset<128>;
int d;Z scale;double budget;auto start=std::chrono::steady_clock::now();
double elapsed(){return std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();}
void check(){if(elapsed()>budget)throw std::runtime_error("time_budget_exhausted");}
std::vector<std::vector<Z>> planes;std::vector<long> objective;
struct Vertex{std::vector<Q>x;std::vector<Z>h;Mask z,known,negative,zero;bool cached=false;Mask cached_mask;Q term;
 Vertex(std::vector<Q> xx,Mask zz):x(xx),z(zz){Z den=1;for(auto a:x)mpz_lcm(den.get_mpz_t(),den.get_mpz_t(),a.get_den_mpz_t());for(auto a:x)h.push_back(a.get_num()*(den/a.get_den()));h.push_back(den);}
};
using V=std::shared_ptr<Vertex>;
struct Poly{std::vector<V>v;Mask faces,positive;};
struct Bounds{Z lo=0,hi=0;};
Z eval(const std::vector<Z>&p,const V&v){Z s=p[d]*v->h[d];for(int j=0;j<d;j++)s+=p[j]*v->h[j];return s;}
struct DInterval{double lo=0,hi=0;bool valid=true;double center=0;bool relative_ok=false;};
DInterval integer_interval(const Z&z){
 double x=z.get_d();if(!std::isfinite(x))return {0,0,false};
 if(Q(x)==Q(z))return {x,x,true,x,true};
 double lo=std::nextafter(x,-std::numeric_limits<double>::infinity());
 double hi=std::nextafter(x,std::numeric_limits<double>::infinity());
 // Check conversion enclosure with exact rationals, once per coordinate.
 if(!std::isfinite(lo)||!std::isfinite(hi)||Q(lo)>Q(z)||Q(hi)<Q(z))return {0,0,false};
 Q error=Q(z)-Q(x);if(error<0)error=-error;Q magnitude=Q(x);if(magnitude<0)magnitude=-magnitude;
 bool relative_ok=error<=magnitude*Q(std::numeric_limits<double>::epsilon());
 return {lo,hi,true,x,relative_ok};
}
bool interval_nonnegative(const std::vector<DInterval>&a,const std::vector<DInterval>&b){
 // At most seven integer products: nonzero inputs/products cannot underflow.
 // Each input's relative error <= epsilon is checked above with exact Q.
 // Product/input errors plus seven-term summation errors are <16*epsilon*B,
 // where B is the computed sum of absolute products (finite, no overflow).
 // The factor 64 also covers rounding when forming the bound itself.
 // Compile without fast-math or contraction; ambiguous signs always use GMP.
 if(a.size()<=7){
  double sum=0,magnitude=0;bool valid=true;
  for(size_t j=0;j<a.size();j++){
   if(!a[j].relative_ok||!b[j].relative_ok){valid=false;break;}
   double product=a[j].center*b[j].center;sum+=product;magnitude+=std::abs(product);
  }
  if(valid&&std::isfinite(sum)&&std::isfinite(magnitude))
   return sum>64*std::numeric_limits<double>::epsilon()*magnitude;
 }
 double lower=0;
 for(size_t j=0;j<a.size();j++){
  if(!a[j].valid||!b[j].valid)return false;
  double products[]={a[j].lo*b[j].lo,a[j].lo*b[j].hi,a[j].hi*b[j].lo,a[j].hi*b[j].hi};
  for(double p:products)if(!std::isfinite(p))return false;
  double term=std::nextafter(*std::min_element(products,products+4),-std::numeric_limits<double>::infinity());
  lower=std::nextafter(lower+term,-std::numeric_limits<double>::infinity());
  if(!std::isfinite(lower))return false;
 }
 return lower>=0;
}
int sign(const Z&v){return mpz_sgn(v.get_mpz_t());}
int plane_sign(int id,const V&v){if(!v->known[id]){int s=sign(eval(planes[id],v));v->known.set(id);v->negative[id]=s<0;v->zero[id]=s==0;}return v->zero[id]?0:v->negative[id]?-1:1;}
Bounds rounded(const Q&q){Q a=q*scale;Bounds b;mpz_fdiv_q(b.lo.get_mpz_t(),a.get_num_mpz_t(),a.get_den_mpz_t());mpz_cdiv_q(b.hi.get_mpz_t(),a.get_num_mpz_t(),a.get_den_mpz_t());return b;}
Bounds weighted(Bounds v,const Q&w){Bounds b;mpz_fdiv_q(b.lo.get_mpz_t(),Z(v.lo*w.get_num()).get_mpz_t(),w.get_den_mpz_t());mpz_cdiv_q(b.hi.get_mpz_t(),Z(v.hi*w.get_num()).get_mpz_t(),w.get_den_mpz_t());return b;}
Poly simplex(){Poly p;for(int i=0;i<=d;i++){std::vector<Q>x(d);if(i)x[i-1]=1;Mask m;for(int j=0;j<=d;j++){if((i==0&&j<d)||(i>0&&j!=i-1))m.set(j);}p.v.push_back(std::make_shared<Vertex>(x,m));p.faces.set(i);p.positive.set(i);}return p;}
std::pair<Poly,Poly> split(const Poly&p,int id){
 std::vector<Z>values;bool hasneg=false,haspos=false;for(auto v:p.v){Z e=eval(planes[id],v);hasneg|=e<0;haspos|=e>0;values.push_back(e);}
 if(!hasneg)return {Poly{},p};if(!haspos)return {p,Poly{}};
 Poly a,b;a.faces=b.faces=p.faces;a.faces.set(id);b.faces.set(id);a.positive=b.positive=p.positive;a.positive.reset(id);b.positive.set(id);
 for(size_t i=0;i<p.v.size();i++){auto v=p.v[i];if(values[i]==0){Mask m=v->z;m.set(id);v=std::make_shared<Vertex>(v->x,m);}if(values[i]<=0)a.v.push_back(v);if(values[i]>=0)b.v.push_back(v);}
 for(size_t i=0;i<p.v.size();i++)for(size_t j=i+1;j<p.v.size();j++){
  if(sign(values[i])*sign(values[j])!=-1)continue;Mask common=p.v[i]->z&p.v[j]->z&p.faces;if(common.count()<size_t(d-1))continue;
  bool edge=true;for(size_t k=0;k<p.v.size();k++)if(k!=i&&k!=j&&(p.v[k]->z&common)==common){edge=false;break;}if(!edge)continue;
  Q fi(values[i],p.v[i]->h[d]),fj(values[j],p.v[j]->h[d]);fi.canonicalize();fj.canonicalize();Q t=fi/(fi-fj);std::vector<Q>x(d);for(int k=0;k<d;k++)x[k]=p.v[i]->x[k]+t*(p.v[j]->x[k]-p.v[i]->x[k]);common.set(id);auto v=std::make_shared<Vertex>(x,common);a.v.push_back(v);b.v.push_back(v);
 }
 if(a.v.size()<size_t(d+1)||b.v.size()<size_t(d+1))throw std::runtime_error("invalid_full_dimensional_split");return {a,b};
}
Q determinant(std::vector<std::vector<Q>> a){Q det=1;int n=a.size();for(int j=0;j<n;j++){int k=j;while(k<n&&a[k][j]==0)k++;if(k==n)return 0;if(k!=j){std::swap(a[k],a[j]);det=-det;}Q pivot=a[j][j];det*=pivot;for(int i=j+1;i<n;i++){Q r=a[i][j]/pivot;for(int l=j+1;l<n;l++)a[i][l]-=r*a[j][l];}}return det;}
long factorial(int n){long f=1;for(int i=2;i<=n;i++)f*=i;return f;}
// Lawrence's cone formula for simple polytopes. All terms evaluated exactly.
bool cone_term(const V&v,Mask active,Q&term){
 if(active.count()!=size_t(d))return false;if(v->cached&&v->cached_mask==active){term=v->term;return true;}
 std::vector<int>ids;for(int i=0;i<int(planes.size());i++)if(active[i])ids.push_back(i);
 std::vector<std::vector<Q>> a(d,std::vector<Q>(d+1));for(int i=0;i<d;i++){for(int j=0;j<d;j++)a[i][j]=planes[ids[j]][i];a[i][d]=objective[i];}
 Q det=1;for(int j=0;j<d;j++){int k=j;while(k<d&&a[k][j]==0)k++;if(k==d)return false;if(k!=j){std::swap(a[k],a[j]);det=-det;}Q pivot=a[j][j];det*=pivot;for(int l=j;l<=d;l++)a[j][l]/=pivot;for(int i=0;i<d;i++)if(i!=j){Q r=a[i][j];for(int l=j;l<=d;l++)a[i][l]-=r*a[j][l];}}
 if(det<0)det=-det;Q den=det*factorial(d),height=0;for(int i=0;i<d;i++){if(a[i][d]==0)return false;den*=a[i][d];height+=v->x[i]*objective[i];}Q num=1;for(int i=0;i<d;i++)num*=height;term=num/den;if(d%2)term=-term;v->cached=true;v->cached_mask=active;v->term=term;return true;
}
long long volumes=0,triangulated=0,simplices=0;
Bounds volume(const Poly&p){
 check();volumes++;if(p.v.empty())return {};Bounds ans;bool simple=true;
 // Drop supporting inequalities whose zero face is contained in another
 // zero face. They are not facets and must not create false non-simplicity.
 Mask actual;std::vector<std::pair<int,std::vector<int>>> fs;
 for(int j=0;j<int(planes.size());j++)if(p.faces[j]){std::vector<int>s;for(size_t i=0;i<p.v.size();i++)if(p.v[i]->z[j])s.push_back(i);if(s.size()>=size_t(d))fs.push_back({j,s});}
 for(auto&f:fs){bool keep=true;for(auto&g:fs)if(f.first!=g.first&&(g.second.size()>f.second.size()||(g.second==f.second&&g.first<f.first))&&std::includes(g.second.begin(),g.second.end(),f.second.begin(),f.second.end())){keep=false;break;}if(keep)actual.set(f.first);}
 for(auto v:p.v){Q term;Mask active=v->z&actual;if(!cone_term(v,active,term)){simple=false;break;}if((active&~p.positive).count()%2)term=-term;Bounds b=rounded(term);ans.lo+=b.lo;ans.hi+=b.hi;}
 if(simple){if(ans.hi<=0)throw std::runtime_error("nonpositive_cone_volume");if(ans.lo<0)ans.lo=0;return ans;}
 triangulated++;ans={};std::vector<int>all;for(size_t i=0;i<p.v.size();i++)all.push_back(i);
 std::function<void(std::vector<int>,int,std::vector<int>)> rec;
 rec=[&](std::vector<int>face,int dim,std::vector<int>prefix){
  if(face.size()==size_t(dim+1)){prefix.insert(prefix.end(),face.begin(),face.end());std::vector<std::vector<Q>> a(d,std::vector<Q>(d));for(int i=0;i<d;i++)for(int j=0;j<d;j++)a[i][j]=p.v[prefix[i+1]]->x[j]-p.v[prefix[0]]->x[j];Q value=determinant(a);if(value<0)value=-value;value/=factorial(d);Bounds b=rounded(value);ans.lo+=b.lo;ans.hi+=b.hi;simplices++;if(simplices%1024==0)check();return;}
  std::set<std::vector<int>> unique;for(int j=0;j<int(planes.size());j++)if(actual[j]){std::vector<int>s;for(int i:face)if(p.v[i]->z[j])s.push_back(i);if(!s.empty()&&s.size()<face.size())unique.insert(s);}
  std::vector<std::vector<int>> facets;for(auto&s:unique){bool maximal=true;for(auto&t:unique)if(t.size()>s.size()&&std::includes(t.begin(),t.end(),s.begin(),s.end())){maximal=false;break;}if(maximal)facets.push_back(s);}
  int anchor=face[0];prefix.push_back(anchor);int used=0;for(auto&s:facets)if(!std::binary_search(s.begin(),s.end(),anchor)){if(s.size()<size_t(dim))throw std::runtime_error("bad_face_lattice");rec(s,dim-1,prefix);used++;}if(!used)throw std::runtime_error("missing_facets");
 };rec(all,d,{});if(ans.hi<=0)throw std::runtime_error("nonpositive_triangulated_volume");return ans;
}
struct Node{Poly p;int next,errors;Bounds v,w;};
struct Less{bool operator()(const Node&a,const Node&b)const{return a.w.hi<b.w.hi;}};
struct Integral{Z lo=0,hi=0,tail=0;long long leaves=0,splits=0;};
std::vector<int>hist,margin;std::vector<Q>powers;
// Preserve legacy statistical-fallback callers; pure geometry passes 1-delta explicitly.
Q return_threshold(991,1000);
Integral integrate(Poly initial,const std::string&name,long accuracy){
 std::priority_queue<Node,std::vector<Node>,Less>queue;Bounds v=volume(initial);queue.push({initial,0,0,v,v});Integral r;r.tail=v.hi;double last=elapsed();
 while(!queue.empty()){
  check();if(r.lo>0&&r.tail*accuracy<=r.lo)break;
  Node n=queue.top();queue.pop();r.tail-=n.w.hi;
  if(n.next==int(hist.size())){r.lo+=n.w.lo;r.hi+=n.w.hi;r.leaves++;}
  else{auto children=split(n.p,hist[n.next]);r.splits++;bool cut=!children.first.v.empty()&&!children.second.v.empty();int k=0;for(Poly*child:{&children.first,&children.second}){int e=n.errors+(k++==0?margin[n.next]:0);if(child->v.empty())continue;Bounds cv=!cut?n.v:volume(*child);Bounds w=weighted(cv,powers[e]);queue.push({std::move(*child),n.next+1,e,cv,w});r.tail+=w.hi;}}
  if(elapsed()-last>5){std::cerr<<name<<" seconds="<<elapsed()<<" leaves="<<r.leaves<<" queue="<<queue.size()<<" lower="<<Q(r.lo,scale).get_d()<<" tail="<<Q(r.tail,scale).get_d()<<std::endl;last=elapsed();}
 }
 r.hi+=r.tail;std::cerr<<name<<" completed seconds="<<elapsed()<<" leaves="<<r.leaves<<" splits="<<r.splits<<std::endl;return r;
}
void print_bounds(const Integral&a){std::cout<<"{\"lower\":\""<<a.lo<<"\",\"upper\":\""<<a.hi<<"\",\"tail\":\""<<a.tail<<"\",\"leaves\":"<<a.leaves<<",\"splits\":"<<a.splits<<"}";}
struct JointNode{Poly p;std::vector<int>pending;int errors;Bounds v,w;};
struct JointLess{bool operator()(const JointNode&a,const JointNode&b)const{return a.w.hi<b.w.hi;}};
std::pair<Integral,Integral> joint_integrate(Poly initial,const std::vector<int>&target,long accuracy,bool certify_early){
 std::priority_queue<JointNode,std::vector<JointNode>,JointLess>queue;Integral den,num;long long processed=0;double last=elapsed();
 auto push=[&](Poly p,Bounds v,std::vector<int>todo,int e){std::vector<int>pending;for(int k:todo){bool neg=false,pos=false;for(auto x:p.v){int s=plane_sign(hist[k],x);neg|=s<0;pos|=s>0;if(neg&&pos)break;}if(neg&&pos)pending.push_back(k);else if(neg)e+=margin[k];}
  Bounds w=weighted(v,powers[e]);den.tail+=w.hi;queue.push({std::move(p),pending,e,v,w});};
 std::vector<int>todo;for(int i=0;i<int(hist.size());i++)todo.push_back(i);push(initial,volume(initial),todo,0);
 while(!queue.empty()){
  check();if(den.lo>0){
   bool above=num.lo*return_threshold.get_den()>=(den.hi+den.tail)*return_threshold.get_num();
   bool below=(num.hi+den.tail)*return_threshold.get_den()<den.lo*return_threshold.get_num();
   // In certification mode a coarse tail tolerance is not a decision.
   // Refine a straddling interval until it separates the requested threshold or time expires.
   if(certify_early?(above||below):(den.tail*accuracy<=den.lo))break;
  }
  JointNode n=queue.top();queue.pop();den.tail-=n.w.hi;processed++;
  if(n.pending.empty()){
   den.lo+=n.w.lo;den.hi+=n.w.hi;den.leaves++;Poly inside=n.p;bool changed=false;
   for(int id:target){bool neg=false,pos=false;for(auto v:inside.v){int s=plane_sign(id,v);neg|=s<0;pos|=s>0;if(neg&&pos)break;}if(!neg)continue;if(!pos){inside.v.clear();break;}inside=split(inside,id).second;changed=true;}
   if(!inside.v.empty()){Bounds good=weighted(changed?volume(inside):n.v,powers[n.errors]);num.lo+=good.lo;num.hi+=good.hi;num.leaves++;}
  }else{
   int chosen=n.pending[0];double best=-1;for(int k:n.pending){int neg=0;for(auto v:n.p.v)neg+=plane_sign(hist[k],v)<0;double score=margin[k]*double(neg)/n.p.v.size();if(score>best){best=score;chosen=k;}}
   std::vector<int>rest;for(int k:n.pending)if(k!=chosen)rest.push_back(k);auto ab=split(n.p,hist[chosen]);den.splits++;if(ab.first.v.empty()||ab.second.v.empty())throw std::runtime_error("adaptive_cut_not_crossing");
   Bounds va=volume(ab.first),vb=volume(ab.second);if(va.lo+vb.lo>n.v.hi||va.hi+vb.hi<n.v.lo)throw std::runtime_error("split_volume_conservation_failed");push(std::move(ab.first),va,rest,n.errors+margin[chosen]);push(std::move(ab.second),vb,rest,n.errors);
  }
  if(elapsed()-last>5){Q lo(num.lo,den.hi+den.tail);std::cerr<<"joint seconds="<<elapsed()<<" leaves="<<den.leaves<<" queue="<<queue.size()<<" lower="<<lo.get_d()<<" tail="<<Q(den.tail,scale).get_d()<<std::endl;last=elapsed();}
 }
 den.hi+=den.tail;num.hi+=den.tail;num.tail=den.tail;num.splits=den.splits;return {den,num};
}
int main(int argc,char**argv){try{
 if(argc!=4&&argc!=5&&argc!=6)throw std::runtime_error("usage input seconds relative_tail_denominator [certify [return_threshold]]");
 if(argc>=5&&std::string(argv[4])!="certify")throw std::runtime_error("expected certify mode");
 if(argc==6){if(return_threshold.set_str(argv[5],10)!=0||return_threshold.get_den()==0)throw std::runtime_error("invalid_return_threshold");return_threshold.canonicalize();if(return_threshold<=0||return_threshold>=1)throw std::runtime_error("invalid_return_threshold");}
 budget=std::stod(argv[2]);long accuracy=std::stol(argv[3]);scale=Z(1)<<160;std::ifstream f(argv[1]);int nh,nt,nall;Q theta;f>>d>>nh>>nt>>nall>>theta;if(d<1||d>6)throw std::runtime_error("dimension");
 for(int i=0;i<d;i++){std::vector<Z>a(d+1);a[i]=1;planes.push_back(a);}std::vector<Z>a(d+1,-1);a[d]=1;planes.push_back(a);
 int maxerror=0;for(int i=0;i<nh;i++){int m;f>>m;std::vector<Z>a(d+1);for(auto&z:a)f>>z;hist.push_back(planes.size());margin.push_back(m);maxerror+=m;planes.push_back(a);}
 std::vector<int>target;for(int i=0;i<nt;i++){std::vector<Z>a(d+1);for(auto&z:a)f>>z;target.push_back(planes.size());planes.push_back(a);}if(planes.size()>128)throw std::runtime_error("plane_budget");
 std::vector<std::vector<Z>>all(nall,std::vector<Z>(d+1));for(auto&a:all)for(auto&z:a)f>>z;if(!f)throw std::runtime_error("bad_input");long base=std::getenv("GEOMETRY_OBJECTIVE_BASE")?std::stol(std::getenv("GEOMETRY_OBJECTIVE_BASE")):37;long c=1;for(int i=0;i<d;i++){objective.push_back(c);c*=base;}if(std::getenv("GEOMETRY_REVERSE_HISTORY")){std::reverse(hist.begin(),hist.end());std::reverse(margin.begin(),margin.end());}powers.push_back(1);for(int i=1;i<=maxerror;i++)powers.push_back(powers.back()*theta/(1-theta));
 Poly full=simplex();Bounds sv=volume(full);Q expected=Q(1,factorial(d));if(Q(sv.lo,scale)>expected||Q(sv.hi,scale)<expected)throw std::runtime_error("simplex_volume_check_failed");

 // A top-1 territory is contained in every actual pairwise winning halfspace.
 // A strict upper bound below the threshold for even one such halfspace is
 // therefore enough to reject this candidate, without building its full cell.
 if(argc>=5){int probes=0;
  for(int id:target){
   if(std::find(all.begin(),all.end(),planes[id])==all.end())continue;
   double full_budget=budget;budget=std::min(full_budget,elapsed()+.5);
   std::pair<Integral,Integral> partial;
   try{partial=joint_integrate(full,std::vector<int>{id},accuracy,true);}
   catch(const std::runtime_error&e){
    budget=full_budget;
    std::cerr<<"necessary-constraint probe inconclusive: "<<e.what()<<std::endl;
    break; // Only the full certification may decide whether another vote is needed.
   }
   budget=full_budget;
   Q upper(partial.second.hi,partial.first.lo);upper.canonicalize();
   if(upper<return_threshold){
    std::cout<<"{\"status\":\"unresolved_or_below_threshold\",\"posterior_lower\":\"0\",\"posterior_upper\":\""<<upper
      <<"\",\"threshold\":\""<<return_threshold<<"\",\"seconds\":"<<elapsed()<<",\"territory_seconds\":0,\"territory_vertices\":0,\"all_constraints\":"<<nall
      <<",\"bits\":160,\"certificate_kind\":\"necessary_constraint_rejection\",\"probe_target_index\":"<<id
      <<",\"probe_matched_database_constraint\":true,\"probes\":"<<(probes+1)<<"}"<<std::endl;
    return 0;
   }
   if(++probes==3)break;
  }
 }
 Poly territory=full;for(int id:target){check();territory=split(territory,id).second;if(territory.v.empty())throw std::runtime_error("empty_territory");}std::cerr<<"territory vertices="<<territory.v.size()<<" seconds="<<elapsed()<<std::endl;
 // Every database constraint, not only floating-point hints, is verified.
 std::vector<std::vector<DInterval>> vertex_intervals;
 for(auto v:territory.v){std::vector<DInterval>h;for(const auto&z:v->h)h.push_back(integer_interval(z));vertex_intervals.push_back(h);}
 long long interval_checks=0,exact_checks=0;bool verify_filter=std::getenv("GEOMETRY_VERIFY_INTERVAL_FILTER")!=nullptr;
 for(size_t i=0;i<all.size();i++){
  if(i%32==0)check();std::vector<DInterval>p;for(const auto&z:all[i])p.push_back(integer_interval(z));
  for(size_t j=0;j<territory.v.size();j++){
   bool passed=interval_nonnegative(p,vertex_intervals[j]);
   if(passed){interval_checks++;if(verify_filter&&eval(all[i],territory.v[j])<0)throw std::runtime_error("invalid_interval_filter");}
   else{exact_checks++;if(eval(all[i],territory.v[j])<0)throw std::runtime_error("unverified_territory_hint");}
  }
 }
 std::cerr<<"constraint checks interval="<<interval_checks<<" exact="<<exact_checks<<std::endl;
 double territory_seconds=elapsed();std::cerr<<"all target constraints verified seconds="<<territory_seconds<<std::endl;
 auto both=joint_integrate(full,target,accuracy,argc>=5);Integral den=both.first,num=both.second;Q lo(num.lo,den.hi),hi(num.hi,den.lo);lo.canonicalize();hi.canonicalize();if(hi>1)hi=1;bool good=lo>=return_threshold;
 std::cout<<"{\"status\":\""<<(good?"certified_geometry":"unresolved_or_below_threshold")<<"\",\"posterior_lower\":\""<<lo<<"\",\"posterior_upper\":\""<<hi<<"\",\"lower_display\":"<<lo.get_d()<<",\"upper_display\":"<<hi.get_d()<<",\"seconds\":"<<elapsed()<<",\"territory_seconds\":"<<territory_seconds<<",\"territory_vertices\":"<<territory.v.size()<<",\"all_constraints\":"<<nall<<",\"bits\":160,\"denominator\":";print_bounds(den);std::cout<<",\"numerator\":";print_bounds(num);std::cout<<",\"volumes\":"<<volumes<<",\"triangulated\":"<<triangulated<<",\"simplices\":"<<simplices<<"}"<<std::endl;
 }catch(std::exception&e){std::cout<<"{\"status\":\"failed\",\"reason\":\""<<e.what()<<"\",\"seconds\":"<<elapsed()<<",\"volumes\":"<<volumes<<",\"triangulated\":"<<triangulated<<",\"simplices\":"<<simplices<<"}"<<std::endl;return 2;}}
