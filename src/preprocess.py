import pandas as pd
import yaml
import sys
import os


params=yaml.safe_load(open("params.yaml"))['preprocess']

def preprocess(input_path,output_path):
    data=pd.read_csv(input_path)


    os.makedirs(os.path.dirname(output_path),exist_ok=True)
    data.to_csv(output_path,index=False)
    print("preprocessed data saved into output file")

if __name__=="__main__":
    print(params)
    preprocess(params['input'],params['output'])