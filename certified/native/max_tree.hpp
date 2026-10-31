#pragma once
#include <algorithm>
#include <numeric>
#include <vector>
#include <cmath>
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
