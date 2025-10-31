#include<iostream>
#include<vector>
#include<string>
#include<random>
#include<cmath>
#include<map>
using namespace std;
static random_device rd;
static mt19937 gen(rd()); // single RNG used across functions

double rand_double(double a, double b) {
    uniform_real_distribution<double> d(a, b);
    return d(gen);
}

int rand_int(int a, int b) {
    // inclusive integer random in [a,b]
    uniform_int_distribution<int> d(a, b);
    return d(gen);
}
// generate up to 1..4 swap operations where each index is in [0, maxIndex-1]
vector<vector<int>> generateRandomVelocity(int maxIndex){
    int no_of_vel = rand_int(1,4);
    vector<vector<int>> vel;
    if (maxIndex <= 0) return vel;
    for(int i=0;i<no_of_vel;i++){
        int a = rand_int(0, maxIndex-1);
        int b = rand_int(0, maxIndex-1);
        vel.push_back({a, b});
    }
    return vel;
}
void applyVelocity(string &input, vector<vector<int>> &vel){
    for(auto &v: vel){
        if (v.size() < 2) continue;
        int i = v[0];
        int j = v[1];
        if (i < 0 || j < 0 || i >= (int)input.size() || j >= (int)input.size()) continue; // safety
        swap(input[i], input[j]);
    }
}
int calcFitness(string path, vector<vector<int>> &dist){
    int ans = 0;
    for(int i=0;i<path.size()-1;i++){
        int x = (path[i]-'A');
        int y = (path[i+1]-'A');
        ans += dist[x][y];
    }
    return ans;
}
vector<vector<int>> subtractTours(string A, string B) {
    vector<vector<int>> swaps;
    string temp = A;
    map<int, int> pos_map;
    for (size_t i = 0; i < temp.size(); ++i) pos_map[temp[i]] = i;
    for (size_t i = 0; i < temp.size(); ++i) {
        if (temp[i] != B[i]) {
            int city1 = temp[i], city2 = B[i];
            int pos1 = i, pos2 = pos_map[city2];
            swap(temp[pos1], temp[pos2]);
            swaps.push_back({pos1, pos2});
            pos_map[city1] = pos2;
            pos_map[city2] = pos1;
        }
    }
    return swaps;
}

int main(){
    vector<vector<int>> dist = {
        {-1,3,6,2,3},
        {3,-1,5,2,3},
        {6,5,-1,6,4},
        {2,2,6,-1,6},
        {3,3,4,6,-1}
    };
    double w = 0.7, c1 = 1.5, c2 = 1.5, r1 = 0.9, r2 = 0.4;
    double cog_factor = r1*c1;
    double soc_factor = r2*c2;

    int no_of_particles = 5;

    int overall_best = 1e9;

    int epochs = 1000;
    string s = "ABCDE";
    vector<string> paths;
    vector<int> fitnesses;
    vector<vector<vector<int>>> velocities;
    //Init things
    for(int i=0;i<no_of_particles;i++){
        string t = s;
        auto v = generateRandomVelocity((int)s.size());
        applyVelocity(t, v);
        t += t[0];
        paths.push_back(t);
        fitnesses.push_back(calcFitness(t,dist));
        v = generateRandomVelocity((int)s.size());
        velocities.push_back(v);
    }
    vector<string> pbest(paths);
    string gbest;

    //Actual process
    for(int e=0;e<epochs;e++){
        int gbest_id = 0; //Denotes the index of particle with gbest
        for(int i=0;i<no_of_particles;i++){
            if(fitnesses[gbest_id]>fitnesses[i]){
                gbest_id = i;
                gbest = paths[i];
            }
        }

        overall_best = min(overall_best, fitnesses[gbest_id]);

        //Update for each particle
        for(int i=0;i<no_of_particles;i++){
            vector<vector<int>> new_vel;
            int first_part = (int)ceil(w*velocities[i].size());
            for(int h=0;h<first_part and h<velocities[i].size();h++){
                new_vel.push_back(velocities[i][h]);
            }
            vector<vector<int>> subVel = subtractTours(pbest[i],paths[i]);
            int second_part = (int)ceil(cog_factor*subVel.size());
            for(int h=0;h<subVel.size() and h<second_part;h++){
                new_vel.push_back(subVel[h]);
            }
            subVel = subtractTours(gbest, paths[i]);
            int third_part = (int)ceil(soc_factor*subVel.size());
            for(int h=0;h<subVel.size() and h<third_part;h++){
                new_vel.push_back(subVel[h]);
            }
            string temp = paths[i].substr(0,no_of_particles);
            applyVelocity(temp, new_vel);
            temp += temp[0];
            //Update values
            paths[i] = temp;
            velocities[i] = new_vel;
            fitnesses[i] = calcFitness(temp,dist);
            if(calcFitness(pbest[i],dist)>calcFitness(paths[i],dist)){
                pbest[i] = paths[i];
            }
        }

        for(auto p: paths){
            cout<<p<<endl;
        }
        cout<<endl;
    }
    cout<<overall_best<<endl;

    return 0;
}