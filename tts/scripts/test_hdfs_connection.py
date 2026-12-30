from hdfs import InsecureClient

# ==========================================
# 1. Connect to HDFS
# ==========================================

HDFS_URL = "http://namenode:9870"
HDFS_USER = "root"

client = InsecureClient(
    HDFS_URL,
    user=HDFS_USER
)

# ==========================================
# 2. Test connection
# ==========================================

print("Connecting to HDFS...")

try:
    status = client.status("/data/silver/segments")

    print("HDFS connection successful!")
    print("Silver directory exists.")
    print("Directory status:", status)

except Exception as e:
    print("HDFS connection failed!")
    print("Error:", str(e))
    raise

# ==========================================
# 3. List Silver files
# ==========================================

print("\nSilver directory contents:")

files = client.list(
    "/data/silver/segments",
    status=True
)

for filename, metadata in files:
    print(
        f"Name: {filename} | "
        f"Type: {metadata['type']} | "
        f"Size: {metadata['length']} bytes"
    )