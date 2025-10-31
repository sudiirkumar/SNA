#include<iostream>
using namespace std;
int main(){
    //VN - 0, NR - 1, FR - 2, VFR - 3
    //LT - 0, AL - 1, A - 2, AR - 3, R - 4
    // vector<vector<double>> distance = {
    //     {INT_MIN, 0.1, 0.8},
    //     {0.1, 0.8, 1.5},
    //     {0.8, 1.5, 2.2},
    //     {1.5, 2.2, INT_MAX}
    // };

    vector<vector<double>> distance = {
        {INT_MIN, 5, 10},
        {5, 10, 15},
        {10, 15, INT_MAX}
    };

    // vector<vector<double>> angle = {
    //     {INT_MIN, -90, -45},
    //     {-90, -45, 0},
    //     {-45, 0, 45},
    //     {0, 45, 90},
    //     {45, 90, INT_MAX}
    // };

    vector<vector<double>> angle = {
        {INT_MIN, 1, 2},
        {1,2,3},
        {2,3,INT_MAX}
    };

    vector<vector<double>> deviation(angle);

    vector<vector<int>> rules = {
        {2,3,1,1,2},
        {2,2,4,2,2},
        {2,2,3,2,2},
        {2,2,2,2,2}
    };
    // double dist = 1.04, ang = 30;
    double dist = 6, ang = 2.2;
    vector<double> a = {1,2,3};
    vector<double> b = {1,2,3};

    vector<int> a_i, b_i;

    vector<vector<double>> dist_val;
    for(int i=0;i<distance.size();i++){
        auto v = distance[i];
        if(dist>v[0] and dist<v[1] and v[0]!=INT_MIN){
            //positive slope
            double mu = (dist-v[0])/(v[1]-v[0]);
            dist_val.push_back({i*1.0,mu});
            a_i.push_back(i);
        }
        else if(dist>v[1] and dist<v[2] and v[2]!=INT_MAX){
            //Negative slope
            double mu = (v[2]-dist)/(v[2]-v[1]);
            dist_val.push_back({1.0*i,mu});
            a_i.push_back(i);
        }
    }

    vector<vector<double>> angle_val;
    for(int i=0;i<angle.size();i++){
        auto v = angle[i];
        if(ang>v[0] and ang<v[1] and v[0]!=INT_MIN){
            //positive slope
            double mu = (ang-v[0])/(v[1]-v[0]);
            angle_val.push_back({1.0*i,mu});
            b_i.push_back(i);
        }
        else if(ang>v[1] and ang<v[2] and v[2]!=INT_MAX){
            //negative slope
            double mu = (v[2]-ang)/(v[2]-v[1]);
            angle_val.push_back({1.0*i,mu});
            b_i.push_back(i);
        }
    }

    vector<double> wts;

    for(int i=0;i<dist_val.size();i++){
        for(int j=0;j<angle_val.size();j++){
            //Find rules and their wts
            auto d = dist_val[i];
            auto a = angle_val[j];

            wts.push_back(d[1]*a[1]);
        }
    }

    vector<double> y;

    for(int i=0;i<a_i.size();i++){
        for(int j=0;j<b_i.size();j++){
            y.push_back(a[a_i[i]]*dist+b[b_i[j]]*ang);
        }
    }

    //Crisp output

    double ans = 0;
    double wt_sum = 0;
    for(int i=0;i<y.size();i++){
        ans += y[i]*wts[i];
        wt_sum += wts[i];
    }
    ans = ans/wt_sum;

    cout<<"Crisp output: "<<ans<<endl;
    return 0;
}