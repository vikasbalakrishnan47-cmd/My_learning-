import pandas as pd
from sklearn.preprocessing import LabelEncoder,OneHotEncoder
from sklearn. preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

df = pd.read_csv("Amazon_Stock_Data.csv")
print(df.head())
print(df.columns)
print(df.info())


total_null =df.isnull().sum()
print(total_null)

print("*************")

duplicates = df.duplicated().sum()
print(duplicates)

categorical_cols = df.select_dtypes(include=['object']).columns
print("categorical columns:",categorical_cols)

le = LabelEncoder()
for col in categorical_cols:
    df[col] = le.fit_transform(df[col])
print(df.head())

scaler = StandardScaler()
df[['Adj Close', 'Close', 'High', 'Low', 'Open', 'Volume']] = scaler.fit_transform(df[['Adj Close', 'Close', 'High', 'Low', 'Open', 'Volume']])


x = df.drop( "Volume",axis=1)
y = df["Volume"]

x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2,random_state=42)
print("Train shape:",x_train.shape)
print("Test shape:",x_test.shape)

def check_dataset(df):
    print("Missing values:\n", df.isnull().sum())
    print("\nDuplicate rows:", df.duplicated().sum())
    print("\nData types:\n", df.dtypes)
    print("\nFirst 5 rows:\n", df.head())

check_dataset(df)