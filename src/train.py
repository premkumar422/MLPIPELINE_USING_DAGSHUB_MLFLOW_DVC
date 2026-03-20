import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle
import yaml
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
from mlflow.models import infer_signature
import os

from sklearn.model_selection import train_test_split,GridSearchCV
import mlflow
from urllib.parse import urlparse

os.environ['MLFLOW_TRACKING_URI']="https://dagshub.com/premkumar422/Machine-Learning-Pipeline.mlflow"
os.environ["MLFLOW_TRACKING_USERNAME"]="premkumar422"
os.environ["MLFLOW_TRACKING_PASSWORD"]="473c79b92a078387e9852b2ffc9878ed495f80d1"


def hyperparameter_tuning(X_train,y_train,param_grid):
    rf=RandomForestClassifier()
    grid_search=GridSearchCV(estimator=rf,param_grid=param_grid,cv=5,n_jobs=-1)
    grid_search.fit(X_train,y_train)
    return grid_search

#Load all the parameters from params.yaml
params=yaml.safe_load(open("params.yaml"))['train']

def train(data_path,model_path,random_state,n_estimators,max_depth):
    data=pd.read_csv(data_path)
    X=data.drop(columns=["Outcome"])
    y=data['Outcome']
    mlflow.set_tracking_uri("https://dagshub.com/premkumar422/Machine-Learning-Pipeline.mlflow")
    with mlflow.start_run():
        X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=random_state)
        signature=infer_signature(X_train,y_train)

        #define hyperparameter grid

        param_grid={
            "n_estimators":[100,200],
            "max_depth":[None,5,10],
            "min_samples_split":[2,5,10],
            "min_samples_leaf":[1,2,4]
        }
        #perform Hyper paramter tuning
        grid_search=hyperparameter_tuning(X_train,y_train,param_grid)
        #Get the best model
        best_model=grid_search.best_estimator_
        #predict and evaluate the model
        y_pred=best_model.predict(X_test)
        accuracy=accuracy_score(y_test,y_pred)
        print(f"Accuracy:{accuracy}")
    
        #Log additional metrics 

        mlflow.log_metric("accuracy",accuracy)
        mlflow.log_param("random_state",random_state)
        mlflow.log_param("best_n_estimators",grid_search.best_params_["n_estimators"])
        mlflow.log_param("max_depth",grid_search.best_params_["max_depth"])
        mlflow.log_param("min_samples_split",grid_search.best_params_["min_samples_split"])
        mlflow.log_param("min_samples_leaf",grid_search.best_params_["min_samples_leaf"])
        mlflow.sklearn.log_model(best_model,"model",signature=signature)

        #log the confusion matrix and classification report

        cm=confusion_matrix(y_test,y_pred)
        cr=classification_report(y_test,y_pred)
        mlflow.log_text(str(cm),"confusion_matrix.txt")
        mlflow.log_text(str(cr),"classification_report.txt")


        tracking_url_type_store=urlparse(mlflow.get_tracking_uri()).scheme
        if tracking_url_type_store!="file":
            mlflow.sklearn.log_model(best_model,"model",registered_model_name="RandomForestClassifier")
        else:
            mlflow.sklearn.log_model(best_model,"model")

        #create a directory to save the model
        os.makedirs(os.path.dirname(model_path),exist_ok=True)

        pickle.dump(best_model,open(model_path,"wb"))

        print("model saved to ",model_path)
        
if __name__=="__main__":
    train(params['data'],params['model'],params['random_state'],params['n_estimators'],params['max_depth'])