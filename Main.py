from pyspark import sql, SparkConf, SparkContext#loading spark classes
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from pyspark.ml.feature import VectorAssembler
from pyspark.sql.functions import col
from keras.models import Model
from sklearn.preprocessing import StandardScaler
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt #use to visualize dataset vallues
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from keras.models import Sequential, load_model
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import VotingClassifier
from xgboost import XGBClassifier
#=================flask code starts here
from flask import Flask, render_template, request, redirect, url_for, session,send_from_directory
import warnings
warnings.filterwarnings('ignore')

#function to initialize spark session
spark_session = sql.SparkSession.builder.appName("HDFS").getOrCreate()
spark_context = SparkContext.getOrCreate(SparkConf().setAppName("HDFS"))
logs = spark_context.setLogLevel("ERROR")
print("Spark Session Initialized with Hadoop HDFS")

#code to load dataset using spark object
dataset = spark_session.read.csv("Dataset/CIC-IDS2017.csv", inferSchema=True, header=True)
column_names = dataset.columns
features_names = column_names[0:len(column_names)-1]
Y = dataset.select('Label')
Y = Y.toPandas()
labels = np.unique(Y['Label'])
le = LabelEncoder()
Y['Label'] = pd.Series(le.fit_transform(Y['Label'].astype(str)))#encode all str columns to numeric

#applying word2vec algorithm to convert dataset into features
dataset = dataset.drop("Label")
dataset = dataset.withColumn("FlowPackets/s", col("FlowPackets/s").cast("double"))
assembler = VectorAssembler(inputCols=features_names, outputCol="features")#vector assembler as RDD to convert dataset into features
# Transform the DataFrame
dataset = assembler.setHandleInvalid("skip").transform(dataset)
X = np.array(dataset.select("features").collect())
X = np.reshape(X, (X.shape[0], X.shape[1] * X.shape[2]))

#dataset processing shuch as shuflling and normalizing
Y = Y.values.ravel()
scaler = StandardScaler()
X = scaler.fit_transform(X)#normalizing or scaling features
indices = np.arange(X.shape[0])
np.random.shuffle(indices)#shuffling dataset
X = X[indices]
Y = Y[indices]

data = np.load("model/data.npy", allow_pickle=True)
X_train, X_test, y_train, y_test = data
X_train1 = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1, 1))
X_test1 = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1, 1))

cnn_model = load_model("model/cnn_weights.hdf5")
deep_stack = Model(inputs = cnn_model.inputs, outputs = cnn_model.layers[-2].output)#creating transfer learning object
train_features = deep_stack.predict(X_train1)#extracting train and test features from CNN as deep stack
test_features = deep_stack.predict(X_test1) 


rf = RandomForestClassifier()
dt = DecisionTreeClassifier()
xg = XGBClassifier(n_estimators=100, objective='binary:logistic', 
                   tree_method='hist', eta=0.01, max_depth=17, enable_categorical=True)
deep_stack_voting = VotingClassifier(estimators=[('rf', rf), ('dt', dt), ('xg', xg)], voting='hard')
deep_stack_voting.fit(train_features, y_train)

app = Flask(__name__)
app.secret_key = 'welcome'

@app.route('/Predict', methods=['GET', 'POST'])
def predictView():
    return render_template('Predict.html', msg='')

def getModel():
    cnn_model = load_model("model/cnn_weights.hdf5")
    return cnn_model

@app.route('/index', methods=['GET', 'POST'])
def index():
    return render_template('index.html', msg='')

@app.route('/AdminLogin', methods=['GET', 'POST'])
def AdminLogin():
    return render_template('AdminLogin.html', msg='')

@app.route('/AdminLoginAction', methods=['GET', 'POST'])
def AdminLoginAction():
    if request.method == 'POST' and 't1' in request.form and 't2' in request.form:
        user = request.form['t1']
        password = request.form['t2']
        if user == "admin" and password == "admin":
            return render_template('AdminScreen.html', msg="Welcome "+user)
        else:
            return render_template('AdminLogin.html', msg="Invalid login details")

@app.route('/Logout')
def Logout():
    return render_template('index.html', msg='')

@app.route('/PredictAction', methods=['GET', 'POST'])
def PredictAction():
    if request.method == 'POST':
        global deep_stack_voting, scaler
        cnn_model = getModel()
        deep_stack = Model(inputs = cnn_model.inputs, outputs = cnn_model.layers[-2].output)#creating transfer learning object
        temp = pd.read_csv("Dataset/testData.csv")
        temp = temp.values
        testData = spark_session.read.csv("Dataset/testData.csv", inferSchema=True, header=True)
        testData = testData.withColumn("FlowPackets/s", col("FlowPackets/s").cast("double"))
        # Transform the DataFrame using vector assembler
        testData = assembler.setHandleInvalid("skip").transform(testData)
        testData = np.array(testData.select("features").collect())
        testData = np.reshape(testData, (testData.shape[0], testData.shape[1] * testData.shape[2]))
        testData = scaler.transform(testData)#normalize test data values
        #extract cnn features uisng deep staack model
        testData1 = np.reshape(testData, (testData.shape[0], testData.shape[1], 1, 1))
        testData1 = deep_stack.predict(testData1)#extracting train and test features from CNN
        predict = deep_stack_voting.predict(testData1)#perform prediction on cnn features using extension model
        output = ""
        for i in range(len(predict)):
            output += "Test Data = "+str(temp[i])+" Predicted As =====> "+labels[predict[i]]+"<br/><br/>"
        return render_template('AdminScreen.html', msg=output)

if __name__ == '__main__':
    app.run()








