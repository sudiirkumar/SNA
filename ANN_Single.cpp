#include<iostream>
#include<vector>
#include<cmath>
using namespace std;

double sigmoid(double x){
    return 1/(1+exp(-x));
}
double random(double a, double b){
    return a+(b-a)*(rand()/RAND_MAX);
}
void train_single(vector<vector<int>> &input, vector<int> &output, double alpha = 0.4, int epochs = 1000, bool verbose=false){
    vector<double> wts = {random(-1,1), random(-1,1), random(-1,1)};
    for(int i=0;i<epochs;i++){
        double error_all = 0;
        for(int j=0;j<4;j++){
            double sum = wts[0] + wts[1]*input[j][0] + wts[2]*input[j][1];
            int out = (sum)>0?1:0;
            double error = output[j] - out;
            error_all += abs(error);
            wts[0] += alpha*error;
            wts[1] += alpha*error*input[j][0];
            wts[2] += alpha*error*input[j][1];
        }
        if(verbose)
            cout<<"Updated weights at epoch "<<i<<": "<<wts[0]<<" "<<wts[1]<<" "<<wts[2]<<endl;
        if(error_all==0){
            cout<<"Converged at epoch "<<i<<endl;
            return;
        }
    }
    cout<<"Could not converge for given epoch"<<endl;
}

void train221(vector<vector<int>> &input, vector<int> &output, double alpha=0.4, int epochs = 1000, bool verbose = false){
    vector<vector<double>> wIH = {{random(-1,1), random(-1,1)},{random(-1,1), random(-1,1)}};
    vector<double> wHO = {random(-1,1), random(-1,1)};
    vector<double> wB = {random(-1,1), random(-1,1), random(-1,1)};

    for(int e=0;e<epochs;e++){
        double error = 0;
        for(int i=0;i<4;i++){
            double I1 = wB[0] + input[i][0]*wIH[0][0] + input[i][1]*wIH[1][0];
            double I2 = wB[1] + input[i][0]*wIH[0][1] + input[i][1]*wIH[1][1];
            double O1 = sigmoid(I1);
            double O2 = sigmoid(I2);

            double I3 = wB[2] + O1*wHO[0] + O2*wHO[1];
            double out = sigmoid(I3);

            cout<<"Epoch "<<e<<" In1: "<<input[i][0]<<" In2: "<<input[i][1]<<" Output: "<<out<<endl;

            error = 0.5*(output[i]-out)*(output[i]-out);

            double err_out = out*(1-out)*error;
            double err_hidd1 = O1*(1-O1)*wHO[0]*err_out;
            double err_hidd2 = O2*(1-O2)*wHO[1]*err_out;
            
            wB[2] += alpha*err_out;
            wHO[0] += alpha*err_out*O1;
            wHO[1] += alpha*err_out*O2;
            
            wB[0] += alpha*err_hidd1;
            wIH[0][0] += alpha*err_hidd1*input[i][0];
            wIH[1][0] += alpha*err_hidd1*input[i][1];
            
            wB[1] += alpha*err_hidd2;
            wIH[0][1] += alpha*err_hidd2*input[i][0];
            wIH[1][1] += alpha*err_hidd2*input[i][1];
        }
        if(verbose){
            cout<<"Weights after epoch "<<e<<endl;
            cout<<"W11: "<<wIH[0][0]<<" W12: "<<wIH[0][1]<<" W21: "<<wIH[1][0]<<" W22: "<<wIH[1][1]<<endl;
            cout<<"W1O: "<<wHO[0]<<" W2O: "<<wHO[1]<<endl;
            cout<<"WB1: "<<wB[0]<<" WB2: "<<wB[1]<<" WBO: "<<wB[2]<<endl;
            cout<<"Absolute error: "<<error<<endl;
        }
        if(error < 1e-4){
            cout<<"Converged at epoch "<<e<<endl;
            break;
        }
    }
    cout<<"Weights after converge: "<<endl;
    cout<<"W11: "<<wIH[0][0]<<" W12: "<<wIH[0][1]<<" W21: "<<wIH[1][0]<<" W22: "<<wIH[1][1]<<endl;
    cout<<"W1O: "<<wHO[0]<<" W2O: "<<wHO[1]<<endl;
    cout<<"WB1: "<<wB[0]<<" WB2: "<<wB[1]<<" WBO: "<<wB[2]<<endl;
}

int main(){
    vector<vector<int>> input = {
        {0,0},
        {0,1},
        {1,0},
        {1,1}
    };
    vector<int> output_and = {0,0,0,1};
    vector<int> output_or = {0,1,1,1};
    vector<int> output_nand = {1,1,1,0};
    vector<int> output_xor = {0,1,1,0};
    vector<int> output_not = {1,0};


    // train_single(input, output_and, 0.4, 1000, true);

    train221(input, output_and, 0.4, 1000, true);

    return 0;
}