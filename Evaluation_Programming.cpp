#include<iostream>
#include<random>
#include<cmath>
using namespace std;
double rand_double(double a, double b) {
    random_device rd;
    mt19937 gen(rd());
    uniform_real_distribution<double> d(a, b);
    return d(gen);
}
double gaussian(double x, double mu = 0.0, double sigma = 1.0) {
    double ans = 1/sqrt(2*sigma*M_PI);
    ans *= exp(-x*x/(2*sigma*sigma));
    return ans;
}
double func(double x, double y){
    return (x*x*x - x*x*y + x*y*y + y*y*y);
}
int main(){
    //Initialisation
    int pop_size = 3;
    vector<pair<double,double>> population;
    for(int i=0;i<pop_size;i++){
        population.push_back({rand_double(1,10),rand_double(-10,10)});
    }
    int epochs = 1000;
    double sigma = 1;
    double all_best = -1;

    for(int e=0;e<epochs;e++){
        //Generate offsprings
        for(int i=0;i<pop_size;i++){
            double new_x = population[i].first + gaussian(population[i].first, 0, sigma);
            double new_y = population[i].second + gaussian(population[i].second, 0, sigma);
            if(new_x>=1 and new_x<=10 and new_y>=-10 and new_y<=10)
                population.push_back({new_x, new_y});
        }
        vector<pair<double, double>> new_pop;
        vector<pair<double, int>> temp;
        for(int i=0;i<population.size();i++){
            double fitness = func(population[i].first, population[i].second);
            all_best = max(all_best, fitness);
            temp.push_back({fitness, i});
        }
        sort(temp.begin(), temp.end());
        reverse(temp.begin(), temp.end());
        for(int i=0;i<pop_size;i++){
            new_pop.push_back(population[temp[i].second]);
        }
        population = new_pop;
        double t_dash = 1.0/sqrt(2*sqrt(2));
        double t = 1.0/sqrt(2*2);
        sigma = sigma*exp((t_dash+t)*gaussian(sigma));
    }
    cout<<"Final best maximum value: "<<all_best<<endl;
    return 0;
}