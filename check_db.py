import sqlite3

conn = sqlite3.connect("isl_predictions.db")
cursor = conn.cursor()

cursor.execute("SELECT COUNT(*) FROM predictions")  
count = cursor.fetchone()[0]

print("Total records in database:", count)

cursor.execute("SELECT * FROM predictions")
rows = cursor.fetchall()
print("Database Records:", rows)  

conn.close()
