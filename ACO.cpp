#include<iostream>
#include<cmath>
using namespace std;
int main(){
    vector<vector<int>> dist = {
        {-1,3,6,2,3},
        {3,-1,5,2,3},
        {6,5,-1,6,4},
        {2,2,6,-1,6},
        {3,3,4,6,-1}
    };
    vector<vector<double>> phero = {
        {0,1,1,1,1},
        {1,0,1,1,1},
        {1,1,0,1,1},
        {1,1,1,0,1},
        {1,1,1,1,0}
    };
    //consider no of city = no of ants
    int no_of_ants = 5;
    double alpha = 0.7, beta = 0.7, Q = 1;
    double rho = 0.5;

    int epochs = 1000;
    int best_of_all = 1e9;
    vector<char> start_city = {'A','B','C','D','E'};

    for(int e=0;e<epochs;e++){
        int best_fitness = 1e9;
        vector<string> paths;
        vector<int> fitnesses(no_of_ants);
        for(int i=0;i<no_of_ants;i++){
            string path = "";
            vector<bool> vis(no_of_ants,false);
            vis[(int)(start_city[i]-'A')] = true;
            int fitness = 0;
            char last = 'A'+i;
            path += last;
            for(int z=0;z<no_of_ants-1;z++){
                double maxm = -1;
                double max_j = -1;
                char max_c;
                for(int j=0;j<no_of_ants;j++){
                    if(vis[j])
                        continue;
                    double x = pow(phero[last-'A'][j],alpha)*pow(1.0/dist[last-'A'][j], beta);
                    // cout<<j<<" "<<x<<endl;
                    if(x>maxm){
                        max_j = j;
                        maxm = x;
                        max_c = 'A'+j;
                    }
                }
                vis[max_j] = true;
                fitness += dist[last-'A'][max_j];
                path += max_c;
                last = max_c;
            }
            path += 'A'+i;
            fitness += dist[last-'A'][i];
            fitnesses[i] = fitness;
            best_fitness = min(best_fitness, fitness);
            // cout<<i+1<<". Fitness: "<<fitness<<" Path: "<<path<<endl;
            paths.push_back(path);
        }
        // for(int h=0;h<no_of_ants;h++){
        //     cout<<h+1<<". Path: "<<paths[h]<<", Fitness: "<<fitnesses[h]<<endl;
        // }
        cout<<"Best fitness after epoch "<<e<<" : "<<best_fitness<<endl;
        //Pheromone update
        for(int i=0;i<no_of_ants;i++){
            for(int j=0;j<no_of_ants;j++){
                if(i==j) continue;
                double extra = 0;
                for(int k=0;k<no_of_ants;k++){
                    string temp = "";
                    temp += ('A'+i);
                    temp += ('A'+j);
                    if(paths[k].find(temp)!=string::npos){
                        extra += (1.0/fitnesses[k]);
                    }
                }
                phero[i][j] = (1-rho)*phero[i][j] + extra;
            }
        }
        // for(int i=0;i<no_of_ants;i++){
        //     for(int j=0;j<no_of_ants;j++){
        //         cout<<phero[i][j]<<" ";
        //     }
        //     cout<<endl;
        // }
        best_of_all = min(best_of_all,best_fitness);
    }
    cout<<"Best fitness after all iteration: "<<best_of_all<<endl;
    return 0;
}