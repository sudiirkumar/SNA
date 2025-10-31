#include<iostream>
#include<climits>
#include<map>
using namespace std;
int main(){
    //VN - 0, NR - 1, FR - 2, VFR - 3
    //LT - 0, AL - 1, A - 2, AR - 3, R - 4
    vector<vector<double>> distance = {
        {INT_MIN, 0.1, 0.8},
        {0.1, 0.8, 1.5},
        {0.8, 1.5, 2.2},
        {1.5, 2.2, INT_MAX}
    };

    vector<vector<double>> angle = {
        {INT_MIN, -90, -45},
        {-90, -45, 0},
        {-45, 0, 45},
        {0, 45, 90},
        {45, 90, INT_MAX}
    };

    vector<vector<double>> deviation(angle);

    vector<vector<int>> rules = {
        {2,3,1,1,2},
        {2,2,4,2,2},
        {2,2,3,2,2},
        {2,2,2,2,2}
    };
    double dist = 1.04, ang = 30;

    vector<vector<double>> dist_val;
    for(int i=0;i<distance.size();i++){
        auto v = distance[i];
        if(dist>v[0] and dist<v[1]){
            //positive slope
            double mu = (dist-v[0])/(v[1]-v[0]);
            dist_val.push_back({i*1.0,mu});
        }
        else if(dist>v[1] and dist<v[2]){
            //Negative slope
            double mu = (v[2]-dist)/(v[2]-v[1]);
            dist_val.push_back({1.0*i,mu});
        }
    }

    vector<vector<double>> angle_val;
    for(int i=0;i<angle.size();i++){
        auto v = angle[i];
        if(ang>v[0] and ang<v[1]){
            //positive slope
            double mu = (ang-v[0])/(v[1]-v[0]);
            angle_val.push_back({1.0*i,mu});
        }
        else if(ang>v[1] and ang<v[2]){
            //negative slope
            double mu = (v[2]-ang)/(v[2]-v[1]);
            angle_val.push_back({1.0*i,mu});
        }
    }

    map<int, double> fuzzy_out;

    for(int i=0;i<dist_val.size();i++){
        for(int j=0;j<angle_val.size();j++){
            //Find rules and their values
            auto d = dist_val[i];
            auto a = angle_val[j];

            int r = rules[d[0]][a[0]];
            double v = min(d[1],a[1]);

            if(fuzzy_out.find(r)==fuzzy_out.end()){
                fuzzy_out[r] = v;
            }
            else{
                fuzzy_out[r] = max(fuzzy_out[r], v);
            }
        }
    }

    for(auto m: fuzzy_out){
        cout<<m.first<<" "<<m.second<<endl;
    }
    return 0;
}