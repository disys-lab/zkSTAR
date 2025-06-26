import pandas as pd

# Load the CSV file
file_path = 'hai-test2.csv'  # Replace with your file path
df = pd.read_csv(file_path)

# Convert the 'timestamp' column to datetime
df['timestamp'] = pd.to_datetime(df['timestamp'])

# Define the start and end of the desired time range
start_time = '2022-08-19 15:00:00'
end_time = '2022-08-19 15:30:00'

# Filter the data within the specified time range
filtered_df = df[(df['timestamp'] >= start_time) & (df['timestamp'] <= end_time)]

# Save the filtered data to a new CSV file
filtered_df.to_csv('AP25.csv', index=False)
