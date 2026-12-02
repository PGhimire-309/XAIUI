from sklearn.datasets import fetch_california_housing


def load():
    housing = fetch_california_housing(as_frame=True)
    return housing.frame.rename(columns={"MedHouseVal": "target"})