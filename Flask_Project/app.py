from flask import Flask, render_template, request
import os
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, MinMaxScaler, Normalizer

from preprocessing import (
    load_dataset,
    get_categorical_columns,
    apply_encoding
)


app = Flask(__name__)


UPLOAD_FOLDER = "uploads"
CHART_FOLDER = os.path.join("static", "charts")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(CHART_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


latest_summary = {}

def create_summary(
    df,
    filename,
    excel_name,
    filepath
):

    missing_values = []

    for column in df.columns:

        missing_values.append({
            "column": column,
            "missing": int(
                df[column].isna().sum()
            )
        })


    id_column = next(
        (
            column
            for column in df.columns
            if "id" in column.lower()
        ),
        None
    )


    name_column = next(
        (
            column
            for column in df.columns
            if "name" in column.lower()
        ),
        None
    )


    students = []

    if id_column and name_column:

        for _, row in df.iterrows():

            students.append({

                "id": row[id_column],

                "name": row[name_column]

            })


    try:

        statistics = (
            df.describe(
                include="all"
            )
            .fillna("")
            .to_html(
                classes="table",
                index=True
            )
        )

    except Exception:

        statistics = ""


    preview = (
        df.head(10)
        .to_html(
            classes="table",
            index=False
        )
    )


    return {

        "filename": filename,

        "excel_name": excel_name,

        "filepath": filepath,

        "total_students": len(df),

        "total_columns": len(df.columns),

        "duplicate_rows": int(
            df.duplicated().sum()
        ),

        "column_names": df.columns.tolist(),

        "missing_values": missing_values,

        "statistics": statistics,

        "preview": preview,

        "students": students
    }


def get_missing_values(df):

    missing_data = []

    for column in df.columns:

        missing_data.append({

            "column": column,

            "missing": int(
                df[column].isna().sum()
            )

        })

    return missing_data

def apply_scaling(df, method):

    result = df.copy()

    numeric_columns = (
        result
        .select_dtypes(include="number")
        .columns
    )


    if len(numeric_columns) == 0:

        raise ValueError(
            "No numerical columns found for scaling."
        )


    if method == "standard":

        scaler = StandardScaler()


    elif method == "minmax":

        scaler = MinMaxScaler()


    elif method == "normalize":

        scaler = Normalizer()


    else:

        raise ValueError(
            "Invalid scaling method."
        )


    result[numeric_columns] = scaler.fit_transform(
        result[numeric_columns]
    )


    return result


def create_visualization(
    df,
    graph_type,
    column,
    second_column,
    chart_folder
):

    chart_path = os.path.join(
        chart_folder,
        "chart.png"
    )


    if os.path.exists(chart_path):

        os.remove(chart_path)


    if graph_type == "histogram":

        if column not in df.columns:

            raise ValueError(
                "Please select a valid column."
            )

        plt.figure(figsize=(8, 5))

        df[column].dropna().hist()

        plt.title(
            f"{column} - Histogram"
        )

        plt.xlabel(column)

        plt.ylabel("Frequency")


    elif graph_type == "boxplot":

        if column not in df.columns:

            raise ValueError(
                "Please select a valid column."
            )

        plt.figure(figsize=(8, 5))

        df.boxplot(
            column=column
        )

        plt.title(
            f"{column} - Boxplot"
        )


    elif graph_type == "countplot":

        if column not in df.columns:

            raise ValueError(
                "Please select a valid column."
            )

        plt.figure(figsize=(8, 5))

        sns.countplot(
            x=df[column]
        )

        plt.title(
            f"{column} - Count Plot"
        )

        plt.xticks(
            rotation=45
        )


    elif graph_type == "piechart":

        if column not in df.columns:

            raise ValueError(
                "Please select a valid column."
            )

        values = (
            df[column]
            .value_counts()
        )

        plt.figure(figsize=(7, 7))

        plt.pie(
            values,
            labels=values.index,
            autopct="%1.1f%%"
        )

        plt.title(
            f"{column} - Pie Chart"
        )

    elif graph_type == "scatter":

        numeric_columns = (
            df
            .select_dtypes(include="number")
            .columns
            .tolist()
        )


        if len(numeric_columns) < 2:

            raise ValueError(
                "At least two numerical columns "
                "are required."
            )


        x_column = column

        y_column = second_column


        if x_column not in numeric_columns:

            x_column = numeric_columns[0]


        if y_column not in numeric_columns:

            y_column = numeric_columns[1]


        plt.figure(figsize=(8, 5))

        plt.scatter(
            df[x_column],
            df[y_column]
        )

        plt.xlabel(x_column)

        plt.ylabel(y_column)

        plt.title(
            f"{x_column} vs {y_column}"
        )

    elif graph_type == "correlation":

        numeric_df = (
            df
            .select_dtypes(include="number")
        )


        if numeric_df.shape[1] < 2:

            raise ValueError(
                "At least two numerical columns "
                "are required."
            )


        plt.figure(
            figsize=(9, 7)
        )

        sns.heatmap(
            numeric_df.corr(),
            annot=True,
            cmap="coolwarm"
        )

        plt.title(
            "Correlation Matrix"
        )

    elif graph_type == "heatmap":

        plt.figure(
            figsize=(10, 6)
        )

        sns.heatmap(
            df.isnull(),
            cbar=False
        )

        plt.title(
            "Missing Values Heatmap"
        )

    elif graph_type == "pairplot":

        numeric_df = (
            df
            .select_dtypes(include="number")
        )


        if numeric_df.shape[1] < 2:

            raise ValueError(
                "At least two numerical columns "
                "are required."
            )


        pair_plot = sns.pairplot(
            numeric_df
        )

        pair_plot.fig.suptitle(
            "Pairwise Scatter Plot",
            y=1.02
        )

        pair_plot.savefig(
            chart_path
        )

        plt.close("all")

        return chart_path


    else:

        raise ValueError(
            "Invalid graph type."
        )


    plt.tight_layout()

    plt.savefig(
        chart_path
    )

    plt.close("all")

    return chart_path

@app.route("/")
def home():

    return render_template(
        "index.html"
    )

@app.route(
    "/upload",
    methods=["GET", "POST"]
)
def upload():

    global latest_summary


    if request.method == "GET":

        return render_template(
            "upload.html"
        )


    if "dataset" not in request.files:

        return render_template(
            "upload.html",
            message="Please select a dataset.",
            status="error"
        )


    file = request.files["dataset"]


    if file.filename == "":

        return render_template(
            "upload.html",
            message="No file selected.",
            status="error"
        )


    filename = file.filename


    allowed_extensions = (
        ".csv",
        ".xlsx",
        ".xls"
    )


    if not filename.lower().endswith(
        allowed_extensions
    ):

        return render_template(
            "upload.html",
            message="Only CSV and Excel files are allowed.",
            status="error"
        )


    filepath = os.path.join(
        app.config["UPLOAD_FOLDER"],
        filename
    )


    file.save(filepath)


    try:

        df = load_dataset(
            filepath
        )

    except Exception as e:

        return render_template(
            "upload.html",
            message=f"Error Reading File: {e}",
            status="error"
        )

    excel_name = ""


    if filename.lower().endswith(
        ".csv"
    ):

        excel_name = (
            os.path.splitext(filename)[0]
            + ".xlsx"
        )


        excel_path = os.path.join(
            app.config["UPLOAD_FOLDER"],
            excel_name
        )


        try:

            df.to_excel(
                excel_path,
                index=False
            )

        except Exception:

            excel_name = ""


    else:

        excel_name = filename

    latest_summary = create_summary(

        df,

        filename,

        excel_name,

        filepath

    )


    return render_template(
        "summary.html",
        **latest_summary
    )

@app.route("/summary")
def summary():

    if not latest_summary:

        return render_template(

            "summary.html",

            filename="No dataset uploaded",

            excel_name="-",

            total_students=0,

            total_columns=0,

            duplicate_rows=0,

            column_names=[],

            missing_values=[],

            statistics="",

            preview="",

            students=[]

        )


    return render_template(
        "summary.html",
        **latest_summary
    )

@app.route("/missing-values")
def missing_values():

    if (
        not latest_summary
        or "filepath" not in latest_summary
    ):

        return render_template(

            "missingvalue.html",

            columns=[],

            missing_values=[],

            total_columns=0,

            columns_with_missing=0,

            total_missing=0

        )


    filepath = latest_summary[
        "filepath"
    ]


    try:

        df = load_dataset(
            filepath
        )


        missing_data = get_missing_values(
            df
        )


        columns = df.columns.tolist()


        total_missing = sum(

            item["missing"]

            for item in missing_data

        )


        columns_with_missing = sum(

            1

            for item in missing_data

            if item["missing"] > 0

        )


        return render_template(

            "missingvalue.html",

            columns=columns,

            missing_values=missing_data,

            total_columns=len(
                df.columns
            ),

            columns_with_missing=
                columns_with_missing,

            total_missing=
                total_missing

        )


    except Exception as e:

        return render_template(

            "missingvalue.html",

            columns=[],

            missing_values=[],

            total_columns=0,

            columns_with_missing=0,

            total_missing=0,

            error=str(e)

        )

@app.route("/encoding", methods=["GET", "POST"])
def encoding():

    global latest_summary

    if not latest_summary or "filepath" not in latest_summary:

        return render_template(
            "encoding.html",
            columns=[],
            categorical_columns=[],
            target_columns=[],
            selected_column="",
            selected_method="",
            selected_target="",
            tables=None,
            message=None,
            error="Please upload a dataset first."
        )

    filepath = latest_summary["filepath"]

    try:

        df = load_dataset(filepath)

        columns = df.columns.tolist()

        categorical_columns = get_categorical_columns(df)

        target_columns = columns

        selected_column = ""
        selected_method = ""
        selected_target = ""

        tables = None
        message = None
        error = None

        if request.method == "POST":

            selected_column = request.form.get(
                "column",
                ""
            )

            selected_method = request.form.get(
                "method",
                ""
            )

            selected_target = request.form.get(
                "target_column",
                ""
            )

            if not selected_column:

                error = "Please select a categorical column."

            elif not selected_method:

                error = "Please select an encoding method."

            elif (
                selected_method == "target"
                and not selected_target
            ):

                error = "Please select a target column."

            else:

                try:

                    encoded_df = apply_encoding(
                        df=df,
                        method=selected_method,
                        column=selected_column,
                        target_column=selected_target
                    )

                    tables = encoded_df.head(20).to_html(
                        classes="table",
                        index=False
                    )

                    message = "Encoding applied successfully!"

                except Exception as e:

                    error = str(e)

        return render_template(
            "encoding.html",
            columns=columns,
            categorical_columns=categorical_columns,
            target_columns=target_columns,
            selected_column=selected_column,
            selected_method=selected_method,
            selected_target=selected_target,
            tables=tables,
            message=message,
            error=error
        )

    except Exception as e:

        return render_template(
            "encoding.html",
            columns=[],
            categorical_columns=[],
            target_columns=[],
            selected_column="",
            selected_method="",
            selected_target="",
            tables=None,
            message=None,
            error="Error loading dataset: " + str(e)
        )

@app.route(
    "/scaling",
    methods=["GET", "POST"]
)
def scaling():

    if not latest_summary:

        return render_template(

            "scaling.html",

            tables="",

            columns=[]

        )


    filepath = latest_summary[
        "filepath"
    ]


    try:

        df = load_dataset(
            filepath
        )

    except Exception as e:

        return render_template(

            "scaling.html",

            tables="",

            columns=[],

            error=str(e)

        )


    tables = ""


    if request.method == "POST":

        method = request.form.get(
            "method",
            "standard"
        )


        try:

            scaled_df = apply_scaling(

                df,

                method

            )


            tables = (
                scaled_df
                .head(10)
                .to_html(
                    classes="table",
                    index=False
                )
            )


        except Exception as e:

            return render_template(

                "scaling.html",

                tables="",

                columns=df.columns.tolist(),

                error=str(e)

            )


    return render_template(

        "scaling.html",

        tables=tables,

        columns=df.columns.tolist()

    )

@app.route(
    "/visualization",
    methods=["GET", "POST"]
)
def visualization():

    if not latest_summary:

        return render_template(

            "visualization.html",

            columns=[],

            numeric_columns=[],

            chart=False

        )


    filepath = latest_summary[
        "filepath"
    ]


    try:

        df = load_dataset(
            filepath
        )

    except Exception as e:

        return render_template(

            "visualization.html",

            columns=[],

            numeric_columns=[],

            chart=False,

            error=str(e)

        )


    columns = df.columns.tolist()


    numeric_columns = (
        df
        .select_dtypes(
            include="number"
        )
        .columns
        .tolist()
    )


    chart = False


    if request.method == "POST":

        graph_type = request.form.get(
            "graph_type",
            ""
        )


        column = request.form.get(
            "column",
            ""
        )


        second_column = request.form.get(
            "second_column",
            ""
        )


        try:

            chart_file = create_visualization(

                df=df,

                graph_type=graph_type,

                column=column,

                second_column=second_column,

                chart_folder=CHART_FOLDER

            )


            if chart_file:

                chart = True


        except Exception as e:

            return render_template(

                "visualization.html",

                columns=columns,

                numeric_columns=
                    numeric_columns,

                chart=False,

                error=str(e)

            )


    return render_template(

        "visualization.html",

        columns=columns,

        numeric_columns=
            numeric_columns,

        chart=chart

    )

if __name__ == "__main__":

    app.run(
        debug=True,
        use_reloader=False
    )