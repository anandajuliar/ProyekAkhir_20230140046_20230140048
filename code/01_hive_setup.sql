-- 1. Membuat database Data Warehouse
CREATE DATABASE IF NOT EXISTS chicago_crime_db;
USE chicago_crime_db;

-- 2. Membuat External Table yang memetakan dataset mentah di HDFS
CREATE EXTERNAL TABLE IF NOT EXISTS raw_crimes (
    id STRING,
    case_number STRING,
    crime_date STRING,
    block STRING,
    iucr STRING,
    primary_type STRING,
    description STRING,
    location_description STRING,
    arrest STRING,
    domestic STRING,
    beat STRING,
    district STRING,
    ward STRING,
    community_area STRING,
    fbi_code STRING,
    x_coordinate STRING,
    y_coordinate STRING,
    year STRING,
    updated_on STRING,
    latitude STRING,
    longitude STRING,
    location STRING
)
ROW FORMAT SERDE 'org.apache.hadoop.hive.serde2.OpenCSVSerde'
WITH SERDEPROPERTIES (
    "separatorChar" = ",",
    "quoteChar"     = "\""
)
STORED AS TEXTFILE
LOCATION '/user/chicago_crime/raw'
TBLPROPERTIES ("skip.header.line.count"="1");

-- 3. Verifikasi tabel dan sampling data
SHOW TABLES;
SELECT id, primary_type, district, year, latitude, longitude FROM raw_crimes LIMIT 5;