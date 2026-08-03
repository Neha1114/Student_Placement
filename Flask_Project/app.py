from flask import Flask, render_template, request
import pandas as pd
import os
app=Flask(__name__)
UPLOAD_FOLDER="uploads"
os.makedirs(UPLOAD_FOLDER,exist_ok=True)
app.config["UPLOAD_FOLDER"]=UPLOAD_FOLDER
latest_summary={}
@app.route("/")
def home():
    return render_template("index.html")
@app.route("/upload",methods=["GET","POST"])
def upload():
    global latest_summary
    if request.method=="POST":
        if "dataset" not in request.files:
            return render_template("upload.html",message="Please select a file.",status="error")
        file=request.files["dataset"]
        if file.filename=="":
            return render_template("upload.html",message="No file selected.",status="error")
        filename=file.filename
        path=os.path.join(app.config["UPLOAD_FOLDER"],filename)
        file.save(path)
        try:
            if filename.lower().endswith(".csv"):
                df=pd.read_csv(path)
                excel_name=filename.rsplit(".",1)[0]+".xlsx"
                df.to_excel(os.path.join(app.config["UPLOAD_FOLDER"],excel_name),index=False)
            elif filename.lower().endswith((".xlsx",".xls")):
                df=pd.read_excel(path)
                excel_name=filename
            else:
                return render_template("upload.html",message="Only CSV/Excel files allowed.",status="error")
        except Exception as e:
            return render_template("upload.html",message=f"Error Reading File: {e}",status="error")
        latest_summary={"filename":filename,"excel_name":excel_name,"total_students":len(df),"total_columns":len(df.columns),"duplicate_rows":int(df.duplicated().sum()),"column_names":df.columns.tolist(),"missing_values":[{"column":c,"missing":int(df[c].isna().sum())} for c in df.columns],"statistics":df.describe(include="all").fillna("").to_html(classes="table",index=True),"preview":df.head(10).to_html(classes="table",index=False),"students":[]}
        id_col=next((c for c in df.columns if "id" in c.lower()),None)
        name_col=next((c for c in df.columns if "name" in c.lower()),None)
        if id_col and name_col:
            latest_summary["students"]=[{"id":r[id_col],"name":r[name_col]} for _,r in df.iterrows()]
        return render_template("summary.html",**latest_summary)
    return render_template("upload.html")
@app.route("/summary")
def summary():
    return render_template("summary.html",**latest_summary) if latest_summary else render_template("summary.html")
if __name__=="__main__":
    app.run(debug=True)