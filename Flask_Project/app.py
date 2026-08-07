from flask import Flask, render_template, request
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import os

from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import Normalizer

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
CHART_FOLDER = os.path.join("static", "charts")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(CHART_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
latest_summary = {}


def load_dataframe(path):
    if path.lower().endswith(".csv"):
        return pd.read_csv(path)
    return pd.read_excel(path)


def save_default_chart(df):
    numeric = df.select_dtypes(include="number").columns
    if len(numeric) == 0:
        return
    col = numeric[0]
    plt.figure(figsize=(6, 4))
    df[col].value_counts().head(10).plot(kind="bar")
    plt.title(f"{col} Distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_FOLDER, "chart.png"))
    plt.close()


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/upload", methods=["GET", "POST"])
def upload():
    global latest_summary

    if request.method == "GET":
        return render_template("upload.html")

    file = request.files.get("dataset")
    if not file or file.filename == "":
        return render_template("upload.html", message="Please select a file.", status="error")

    filename = file.filename
    path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(path)

    try:
        df = load_dataframe(path)
        if filename.lower().endswith(".csv"):
            excel_name = filename.rsplit(".", 1)[0] + ".xlsx"
            df.to_excel(os.path.join(UPLOAD_FOLDER, excel_name), index=False)
        elif filename.lower().endswith((".xlsx", ".xls")):
            excel_name = filename
        else:
            return render_template("upload.html", message="Only CSV/Excel files allowed.", status="error")

        save_default_chart(df)

    except Exception as e:
        return render_template("upload.html", message=f"Error Reading File: {e}", status="error")

    latest_summary = {
        "filename": filename,
        "excel_name": excel_name,
        "filepath": path,
        "total_students": len(df),
        "total_columns": len(df.columns),
        "duplicate_rows": int(df.duplicated().sum()),
        "column_names": df.columns.tolist(),
        "missing_values": [{"column": c, "missing": int(df[c].isna().sum())} for c in df.columns],
        "statistics": df.describe(include="all").fillna("").to_html(classes="table table-striped", index=True, border=0),
        "preview": df.head(10).to_html(classes="table table-bordered", index=False, border=0),
        "students": []
    }

    id_col = next((c for c in df.columns if "id" in c.lower()), None)
    name_col = next((c for c in df.columns if "name" in c.lower()), None)
    if id_col and name_col:
        latest_summary["students"] = [{"id": r[id_col], "name": r[name_col]} for _, r in df.iterrows()]

    return render_template("summary.html", **latest_summary)


@app.route("/summary")
def summary():
    return render_template("summary.html", **latest_summary) if latest_summary else render_template("summary.html")
@app.route("/visualization", methods=["GET","POST"])
def visualization():

    global latest_summary

    if latest_summary == {}:

        return render_template(
            "visualization.html",
            columns=[],
            chart=False
        )

    filepath = latest_summary["filepath"]

    if filepath.endswith(".csv"):
        df = pd.read_csv(filepath)
    else:
        df = pd.read_excel(filepath)

    columns = df.columns.tolist()

    chart = False

    if request.method == "POST":

        graph = request.form["graph_type"]

        column = request.form["column"]

        os.makedirs("static/charts", exist_ok=True)

        plt.figure(figsize=(8,5))

        if graph == "histogram":

            df[column].hist()

        elif graph == "boxplot":

            plt.boxplot(df[column].dropna())

        elif graph == "countplot":

            df[column].value_counts().plot(kind="bar")

        elif graph == "piechart":

            df[column].value_counts().plot(
                kind="pie",
                autopct="%1.1f%%"
            )

        elif graph == "scatter":

            numeric = df.select_dtypes(include="number").columns

            if len(numeric) >= 2:

                plt.scatter(
                    df[numeric[0]],
                    df[numeric[1]]
                )

                plt.xlabel(numeric[0])

                plt.ylabel(numeric[1])

        elif graph == "correlation":

            import seaborn as sns

            sns.heatmap(
                df.corr(numeric_only=True),
                annot=True
            )

        elif graph == "heatmap":

            import seaborn as sns

            sns.heatmap(
                df.isnull(),
                cbar=False
            )

        elif graph == "pairplot":

            import seaborn as sns

            sns.pairplot(
                df.select_dtypes(include="number")
            )

            plt.savefig(
                "static/charts/chart.png"
            )

            plt.close()

            chart=True

            return render_template(
                "visualization.html",
                columns=columns,
                chart=chart
            )

        plt.tight_layout()

        plt.savefig(
            "static/charts/chart.png"
        )

        plt.close()

        chart=True

    return render_template(
        "visualization.html",
        columns=columns,
        chart=chart
    )

@app.route("/scaling", methods=["GET", "POST"])
def scaling():

    # Check whether a dataset was uploaded
    if not latest_summary:

        return render_template(
            "scaling.html",
            tables=None,
            message="Please upload a dataset first."
        )

    # Get uploaded file path
    filepath = latest_summary["filepath"]

    # Read the dataset
    if filepath.lower().endswith(".csv"):

        df = pd.read_csv(filepath)

    else:

        df = pd.read_excel(filepath)

    tables = None
    message = None

    # Apply scaling when button is clicked
    if request.method == "POST":

        method = request.form["method"]

        # Select only numerical columns
        numeric_columns = df.select_dtypes(
            include="number"
        ).columns

        # Check if numerical columns exist
        if len(numeric_columns) == 0:

            message = "No numerical columns found in the dataset."

        else:

            # Copy the dataset
            scaled_df = df.copy()

            # Standard Scaling
            if method == "standard":

                scaler = StandardScaler()

                scaled_df[numeric_columns] = scaler.fit_transform(
                    df[numeric_columns]
                )

                message = "Standard Scaling applied successfully."

            # Min-Max Scaling
            elif method == "minmax":

                scaler = MinMaxScaler()

                scaled_df[numeric_columns] = scaler.fit_transform(
                    df[numeric_columns]
                )

                message = "Min-Max Scaling applied successfully."

            # Normalization
            elif method == "normalize":

                scaler = Normalizer()

                scaled_df[numeric_columns] = scaler.fit_transform(
                    df[numeric_columns]
                )

                message = "Normalization applied successfully."

            # Show first 10 rows
            tables = scaled_df.head(10).to_html(
                classes="table",
                index=False
            )

    return render_template(
        "scaling.html",
        tables=tables,
        message=message
    )

if __name__ == "__main__":
    app.run(debug=True)