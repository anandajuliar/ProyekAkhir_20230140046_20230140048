import glob
import os
import shutil
import time
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, dayofweek, expr, make_date, trim, upper, when
from pyspark.ml.feature import IndexToString, StringIndexer, VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

spark = (
    SparkSession.builder
    .appName("ChicagoCrime_HDFSPipeline")
    .config("spark.sql.shuffle.partitions", "8")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")

print("1. Memuat dataset dari HDFS Warehouse (/user/chicago_crime/raw/)...")
hdfs_path = "hdfs://localhost:9000/user/chicago_crime/raw/"
local_sample_path = "data/sample_chicago_crimes.csv"

try:
    df_raw = spark.read.csv(hdfs_path, header=True, inferSchema=True)
    raw_count = df_raw.count()
except Exception:
    print(f"   [Info] HDFS tidak aktif/tidak ditemukan, beralih ke dataset lokal: {local_sample_path}")
    df_raw = spark.read.csv(local_sample_path, header=True, inferSchema=True)
    raw_count = df_raw.count()

print(f"Total baris mentah terbaca: {raw_count}")

print("2. Preprocessing, Bounding Box Filtering & Seleksi Fitur...")
df_clean = (
    df_raw.withColumn("Latitude", col("Latitude").cast("double"))
    .withColumn("Longitude", col("Longitude").cast("double"))
    .withColumn("District", col("District").cast("int"))
    .withColumn("Community Area", col("Community Area").cast("int"))
    .withColumn("Beat", col("Beat").cast("int"))
    .dropna(subset=[
        "Date", "Primary Type", "Location Description", "Arrest", "Domestic",
        "District", "Community Area", "Beat", "Latitude", "Longitude", "FBI Code"
    ])
    .filter(
        (col("Latitude") >= 41.6) & (col("Latitude") <= 42.1) &
        (col("Longitude") >= -88.0) & (col("Longitude") <= -87.5)
    )
)

kategori_valid = [
    "THEFT", "BATTERY", "CRIMINAL DAMAGE", "NARCOTICS", "OTHER OFFENSE",
    "ASSAULT", "BURGLARY", "MOTOR VEHICLE THEFT", "ROBBERY", "DECEPTIVE PRACTICE",
    "CRIMINAL TRESPASS", "PROSTITUTION", "WEAPONS VIOLATION",
    "PUBLIC PEACE VIOLATION", "OFFENSE INVOLVING CHILDREN"
]
df_clean = df_clean.filter(col("Primary Type").isin(kategori_valid))

top_locations = [
    r["Location Description"]
    for r in df_clean.groupBy("Location Description").count().orderBy(col("count").desc()).limit(20).collect()
]
df_clean = (
    df_clean.withColumn(
        "Location_Clean",
        when(col("Location Description").isin(top_locations), col("Location Description")).otherwise("OTHER_LOCATION")
    )
    .withColumn("Is_Arrest", when(upper(trim(col("Arrest").cast("string"))) == "TRUE", 1).otherwise(0))
    .withColumn("Is_Domestic", when(upper(trim(col("Domestic").cast("string"))) == "TRUE", 1).otherwise(0))
)

print("3. Ekstraksi Fitur Waktu & Pengelompokan 4 Kategori Makro...")
df_feature = (
    df_clean.withColumn("Month", expr("split(split(trim(cast(Date as string)), ' ')[0], '/')[0]").cast("int"))
    .withColumn("DayOfMonth", expr("split(split(trim(cast(Date as string)), ' ')[0], '/')[1]").cast("int"))
    .withColumn("Year", expr("split(split(trim(cast(Date as string)), ' ')[0], '/')[2]").cast("int"))
    .withColumn("Hour", expr("split(split(trim(cast(Date as string)), ' ')[1], ':')[0]").cast("int"))
    .dropna(subset=["Month", "DayOfMonth", "Year", "Hour"])
    .withColumn("ParsedDate", make_date(col("Year"), col("Month"), col("DayOfMonth")))
    .withColumn("DayOfWeek", dayofweek(col("ParsedDate")))
    .dropna(subset=["DayOfWeek"])
    .withColumn("Is_Weekend", when(col("DayOfWeek").isin(1, 7), 1).otherwise(0))
)

df_macro = df_feature.withColumn(
    "Macro_Category",
    when(col("Primary Type").isin("THEFT", "BURGLARY", "MOTOR VEHICLE THEFT"), "Property Crime")
    .when(col("Primary Type").isin("BATTERY", "ASSAULT", "ROBBERY"), "Violent Crime")
    .when(col("Primary Type").isin("CRIMINAL DAMAGE", "CRIMINAL TRESPASS", "WEAPONS VIOLATION", "PROSTITUTION", "PUBLIC PEACE VIOLATION"), "Public Order & Vandalism")
    .otherwise("Financial & Other")
)
df_final = df_macro.withColumn(
    "Time_Shift",
    when((col("Hour") >= 6) & (col("Hour") <= 11), "Pagi (06:00-11:59)")
    .when((col("Hour") >= 12) & (col("Hour") <= 17), "Siang (12:00-17:59)")
    .when((col("Hour") >= 18) & (col("Hour") <= 23), "Malam (18:00-23:59)")
    .otherwise("Dini Hari (00:00-05:59)")
)

print("4. Indexing Fitur & Vector Assembly...")
indexer_model = StringIndexer(inputCol="Macro_Category", outputCol="label").fit(df_final)
df_indexed = indexer_model.transform(df_final)
df_indexed = StringIndexer(inputCol="Location_Clean", outputCol="Location_Index").fit(df_indexed).transform(df_indexed)

fitur_input = [
    "Latitude", "Longitude", "District", "Community Area", "Beat",
    "Hour", "DayOfWeek", "DayOfMonth", "Month", "Is_Weekend",
    "Is_Arrest", "Is_Domestic", "Location_Index"
]
data_ml = VectorAssembler(inputCols=fitur_input, outputCol="features", handleInvalid="skip").transform(df_indexed)

print("5. Executing Time-Based Data Splitting...")
max_year = data_ml.agg({"Year": "max"}).collect()[0][0]
train_data = data_ml.filter(col("Year") < max_year).cache()
test_data = data_ml.filter(col("Year") >= max_year).cache()

if train_data.count() == 0 or test_data.count() == 0:
    print("   [Info] Dataset hanya mencakup 1 tahun (mode sampel), beralih ke randomSplit 80:20.")
    train_data, test_data = data_ml.randomSplit([0.8, 0.2], seed=42)
    train_data.cache()
    test_data.cache()

print(f"Tahun Uji (Test Year): {max_year} | Train: {train_data.count()} | Test: {test_data.count()}")

print("\n6. Memulai Eksperimen Hyperparameter Tuning Random Forest...")
param_grid = [
    {"nama": "Exp 1 (Baseline)",      "numTrees": 50,  "maxDepth": 12, "maxBins": 32, "minInstances": 1},
    {"nama": "Exp 2 (Deeper Trees)",  "numTrees": 50,  "maxDepth": 13, "maxBins": 32, "minInstances": 2},
    {"nama": "Exp 3 (More Trees)",    "numTrees": 100, "maxDepth": 13, "maxBins": 32, "minInstances": 5},
    {"nama": "Exp 4 (High Capacity)", "numTrees": 100, "maxDepth": 14, "maxBins": 32, "minInstances": 5},
]
eval_acc  = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy")
eval_f1   = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="f1")
eval_prec = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="weightedPrecision")
eval_rec  = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="weightedRecall")

best_acc, best_predictions, best_exp_name = -1.0, None, ""
print("=" * 95)
for cfg in param_grid:
    t0 = time.time()
    rf = RandomForestClassifier(
        labelCol="label",
        featuresCol="features",
        numTrees=cfg["numTrees"],
        maxDepth=cfg["maxDepth"],
        maxBins=cfg["maxBins"],
        minInstancesPerNode=cfg["minInstances"],
        featureSubsetStrategy="sqrt",
        seed=42,
    )
    preds = rf.fit(train_data).transform(test_data)
    acc = eval_acc.evaluate(preds) * 100
    prec = eval_prec.evaluate(preds) * 100
    rec = eval_rec.evaluate(preds) * 100
    f1 = eval_f1.evaluate(preds) * 100
    print(
        f"{cfg['nama']:<22} | Trees={cfg['numTrees']:<3} Depth={cfg['maxDepth']:<2} MinInst={cfg['minInstances']} "
        f"-> Acc: {acc:.2f}% | Prec: {prec:.2f}% | Rec: {rec:.2f}% | F1: {f1:.2f}% | ({time.time()-t0:.1f}s)"
    )
    if acc > best_acc:
        best_acc, best_predictions, best_exp_name = acc, preds, cfg["nama"]

print("=" * 95)
print(f"Model Terbaik: {best_exp_name} dengan Akurasi {best_acc:.2f}%\n")

predictions_final = IndexToString(
    inputCol="prediction",
    outputCol="Predicted_Macro_Category",
    labels=indexer_model.labels
).transform(best_predictions)

os.makedirs("output", exist_ok=True)
temp_dir = "output/_tmp_tableau_out"
final_csv = "output/Chicagofinal7_wsl.csv"

(
    predictions_final.select(
        "Date", "Year", "Month", "Time_Shift", "District", "Community Area",
        "Beat", "Location_Clean", "Is_Domestic", "Is_Arrest", "Latitude",
        "Longitude", "Macro_Category", "Predicted_Macro_Category"
    )
    .sample(fraction=0.1, seed=42)
    .coalesce(1)
    .write.csv(temp_dir, header=True, mode="overwrite")
)

if os.path.exists(final_csv):
    os.remove(final_csv)
shutil.move(glob.glob(f"{temp_dir}/part-*.csv")[0], final_csv)
shutil.rmtree(temp_dir, ignore_errors=True)

print(f"SELESAI! File CSV siap dipakai di Tableau:\n{os.path.abspath(final_csv)}")
spark.stop()