import pandas as pd

from sklearn.preprocessing import OrdinalEncoder

def load_dataset(filepath):

    if filepath.lower().endswith(".csv"):

        try:

            return pd.read_csv(filepath)

        except Exception:

            return pd.read_csv(
                filepath,
                sep=";"
            )

    elif filepath.lower().endswith(
        (".xlsx", ".xls")
    ):

        return pd.read_excel(filepath)

    else:

        raise ValueError(
            "Only CSV and Excel files are supported."
        )

def get_missing_values(df):

    missing_data = []

    for column in df.columns:

        missing = int(
            df[column].isna().sum()
        )

        missing_data.append({

            "column": column,

            "missing": missing

        })

    return missing_data

def get_categorical_columns(df):

    categorical_columns = []

    for column in df.columns:

        if (
            df[column].dtype == "object"
            or str(df[column].dtype) == "category"
            or str(df[column].dtype).startswith("string")
        ):
            categorical_columns.append(column)

        elif df[column].nunique() <= 10:
            categorical_columns.append(column)

    return categorical_columns

def one_hot_encode(df, column):

    result = df.copy()

    encoded = pd.get_dummies(
        result[column],
        prefix=column,
        dtype=int
    )

    result = result.drop(
        columns=[column]
    )

    result = pd.concat(
        [
            result,
            encoded
        ],
        axis=1
    )

    return result

def ordinal_encode(df, column):

    result = df.copy()

    encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1
    )

    result[column] = encoder.fit_transform(
        result[[column]]
    )

    return result

def target_encode(
    df,
    column,
    target_column
):

    result = df.copy()

    if column == target_column:

        raise ValueError(
            "Categorical column and target column "
            "must be different."
        )


    if target_column not in df.columns:

        raise ValueError(
            "Target column not found."
        )


    target = pd.to_numeric(
        df[target_column],
        errors="coerce"
    )

    if target.isna().all():

        raise ValueError(
            "Target encoding requires a "
            "numeric target column."
        )


    mapping = (
        pd.DataFrame({

            "category": df[column],

            "target": target

        })
        .groupby("category")["target"]
        .mean()
    )


    result[column] = df[column].map(
        mapping
    )


    overall_mean = target.mean()

    result[column] = result[column].fillna(
        overall_mean
    )


    return result

def embedding_encode(
    df,
    column,
    embedding_size=3
):

    result = df.copy()


    categories = (
        result[column]
        .fillna("Missing")
        .astype(str)
        .unique()
        .tolist()
    )

    category_vectors = {}


    number_of_categories = len(
        categories
    )


    for index, category in enumerate(
        categories
    ):

        vector = []

        for dimension in range(
            embedding_size
        ):

            value = (
                (index + 1)
                * (dimension + 1)
            ) / max(
                number_of_categories,
                1
            )

            vector.append(
                round(value, 4)
            )

        category_vectors[
            category
        ] = vector



    for dimension in range(
        embedding_size
    ):

        column_name = (
            f"{column}_embedding_{dimension + 1}"
        )

        result[column_name] = (
            result[column]
            .fillna("Missing")
            .astype(str)
            .map(
                lambda value:
                category_vectors[value][dimension]
            )
        )

    result = result.drop(
        columns=[column]
    )


    return result

def apply_encoding(
    df,
    method,
    column,
    target_column=None
):

    if column not in df.columns:

        raise ValueError(
            "Selected column was not found."
        )


    if method == "onehot":

        return one_hot_encode(
            df,
            column
        )


    elif method == "ordinal":

        return ordinal_encode(
            df,
            column
        )


    elif method == "target":

        if not target_column:

            raise ValueError(
                "Please select a target column "
                "for target encoding."
            )

        return target_encode(
            df,
            column,
            target_column
        )


    elif method == "embedding":

        return embedding_encode(
            df,
            column
        )


    else:

        raise ValueError(
            "Invalid encoding method."
        )