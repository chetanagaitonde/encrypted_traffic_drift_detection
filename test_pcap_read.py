import pyshark

file_path = "data/raw_pcaps/netflix/netflix1.pcap"

cap = pyshark.FileCapture(file_path)

print("Reading packets...\n")

count = 0

for packet in cap:
    try:
        print(
            "Length:", packet.length,
            "Time:", packet.sniff_time
        )
        count += 1
    except:
        pass

    if count == 10:
        break

cap.close()