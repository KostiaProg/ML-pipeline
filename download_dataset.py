import kagglehub
import requests
import pandas as pd

# Datasets
def download():
    card_fraud_detection_dataset = "mlg-ulb/creditcardfraud"
    car_sales_url = "https://github.com/mrdbourke/zero-to-mastery-ml/blob/master/data/car-sales-extended-missing-data.csv"
    car_sales_path = 'D:/Code/Code/Languages/Python/AI_ML/Actual Projects/ML Pipeline/ML-pipeline/data/car_sales.csv'

    # Download
    card_fraud_detection_path = kagglehub.dataset_download(card_fraud_detection_dataset)
    print("Path to fraud.csv:", card_fraud_detection_path)

    try:
        response = requests.get(car_sales_url)
        response.raise_for_status()

        with open(car_sales_path, 'wb') as f:
            f.write(response.content)
        print("Path to car_sales.csv", car_sales_path)
    except Exception as e:
        print(e)

def preprocess_data():
    # get data
    car_sales_path = "D:/Code/Code/Languages/Python/AI_ML/Actual Projects/ML Pipeline/ML-pipeline/data/car_sales.csv"
    car_sales_df = pd.read_csv(car_sales_path)

    # make "Make" numeric
    i = 0
    for make in car_sales_df["Make"].unique():
        car_sales_df.replace(make, i, inplace=True)
        i += 1
    car_sales_df.to_csv(car_sales_path)


# download()
# preprocess_data()