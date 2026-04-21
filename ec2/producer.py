import boto3
import json
import random
import time
import argparse
import uuid
import sys
import signal
from datetime import datetime, timezone
from botocore.exceptions import ClientError

DEVICE_TYPES = ["temperature", "humidity", "pressure", "vibration", "air_quality"]

SENSOR_RANGES = {
    "temperature": {"min": -10.0, "max": 120.0, "unit": "celsius",  "anomaly_threshold": 100.0},
    "humidity":    {"min": 0.0,   "max": 100.0,  "unit": "percent", "anomaly_threshold": 95.0},
    "pressure":    {"min": 900.0, "max": 1100.0, "unit": "hPa",     "anomaly_threshold": 1080.0},
    "vibration":   {"min": 0.0,   "max": 10.0,   "unit": "g-force", "anomaly_threshold": 8.0},
    "air_quality": {"min": 0.0,   "max": 500.0,  "unit": "AQI",     "anomaly_threshold": 300.0},
}

LOCATIONS = ["Bangkok", "Singapore", "Tokyo", "Mumbai", "Sydney", "Seoul", "Jakarta"]


def initialize_devices(num_devices: int) -> list[dict]:
    devices = []
    for i in range(num_devices):
        device_type = DEVICE_TYPES[i % len(DEVICE_TYPES)]
        sensor_cfg  = SENSOR_RANGES[device_type]
        base_value  = random.uniform(
            sensor_cfg["min"] + (sensor_cfg["max"] - sensor_cfg["min"]) * 0.2,
            sensor_cfg["max"] - (sensor_cfg["max"] - sensor_cfg["min"]) * 0.2,
        )
        devices.append({
            "device_id":   f"device-{str(i+1).zfill(3)}",
            "device_type": device_type,
            "location":    random.choice(LOCATIONS),
            "base_value":  base_value,
            "firmware":    f"v{random.randint(1,3)}.{random.randint(0,9)}.{random.randint(0,9)}",
        })
    return devices


def generate_reading(device: dict) -> dict:
    sensor_cfg = SENSOR_RANGES[device["device_type"]]
    drift      = random.uniform(-0.05, 0.05) * (sensor_cfg["max"] - sensor_cfg["min"])

    if random.random() < 0.02:
        value      = random.uniform(sensor_cfg["anomaly_threshold"], sensor_cfg["max"])
        is_anomaly = True
    else:
        value      = max(sensor_cfg["min"], min(sensor_cfg["max"], device["base_value"] + drift))
        is_anomaly = False

    return {
        "event_id":    str(uuid.uuid4()),
        "device_id":   device["device_id"],
        "device_type": device["device_type"],
        "location":    device["location"],
        "firmware":    device["firmware"],
        "timestamp":   datetime.now(timezone.utc).isoformat(),
        "value":       round(value, 2),
        "unit":        sensor_cfg["unit"],
        "is_anomaly":  is_anomaly,
        "threshold":   sensor_cfg["anomaly_threshold"],
    }


def put_single(client, stream_name: str, record: dict) -> bool:
    try:
        client.put_record(
            StreamName=stream_name,
            Data=json.dumps(record).encode("utf-8"),
            PartitionKey=record["device_id"],
        )
        return True
    except ClientError as e:
        code = e.response["Error"]["Code"]
        if code == "ProvisionedThroughputExceededException":
            print(f"  THROTTLED (shard limit hit) — back off or add shards!")
        else:
            print(f"  ClientError: {code} — {e.response['Error']['Message']}")
        return False


def put_batch(client, stream_name: str, records: list[dict]) -> tuple[int, int]:
    kinesis_records = [
        {
            "Data":         json.dumps(r).encode("utf-8"),
            "PartitionKey": r["device_id"],
        }
        for r in records
    ]

    try:
        response      = client.put_records(StreamName=stream_name, Records=kinesis_records)
        failed_count  = response.get("FailedRecordCount", 0)
        success_count = len(kinesis_records) - failed_count

        if failed_count > 0:
            print(f"  {failed_count} records failed in batch (likely ProvisionedThroughputExceededException)")

        return success_count, failed_count

    except ClientError as e:
        print(f"  Batch put failed: {e.response['Error']['Code']}")
        return 0, len(records)


def dry_run_single(record: dict) -> bool:
    tag = "[ANOMALY]" if record["is_anomaly"] else "[OK]"
    print(f"  {tag} {json.dumps(record, indent=2)}\n")
    return True


def dry_run_batch(records: list[dict]) -> tuple[int, int]:
    anomaly_count = sum(1 for r in records if r["is_anomaly"])
    print(f"  [BATCH] {len(records)} records | {anomaly_count} anomalies")
    for record in records:
        tag = "[ANOMALY]" if record["is_anomaly"] else "[OK]"
        print(f"    {tag} {record['device_id']} | {record['device_type']} | "
              f"{record['value']} {record['unit']} | {record['location']}")
    print()
    return len(records), 0


class Stats:
    def __init__(self):
        self.sent      = 0
        self.failed    = 0
        self.anomalies = 0
        self.start     = time.time()

    def report(self, sent: int, failed: int, anomalies: int):
        self.sent      += sent
        self.failed    += failed
        self.anomalies += anomalies

    def print_summary(self):
        elapsed = time.time() - self.start
        rps     = self.sent / elapsed if elapsed > 0 else 0
        print("\n" + "="*50)
        print("  Final Summary")
        print("="*50)
        print(f"  Total sent:     {self.sent:,}")
        print(f"  Total failed:   {self.failed:,}")
        print(f"  Anomalies:      {self.anomalies}")
        print(f"  Elapsed:        {elapsed:.1f}s")
        print(f"  Avg throughput: {rps:.0f} records/sec")
        print("="*50)


def run_producer(args):
    print("\n" + "="*50)
    print("  Kinesis IoT Producer")
    print("="*50)
    print(f"  Stream:   {args.stream}")
    print(f"  Region:   {args.region}")
    print(f"  Mode:     {'Batch (put_records)' if args.mode == 'batch' else 'Single (put_record)'}")
    print(f"  Rate:     {args.rate} records/sec")
    print(f"  Devices:  {args.devices}")
    print(f"  Duration: {'Until Ctrl+C' if args.duration == 0 else f'{args.duration}s'}")
    if args.dry_run:
        print(f"  [DRY RUN] No data will be sent to AWS")
    print("="*50 + "\n")

    client  = None if args.dry_run else boto3.client("kinesis", region_name=args.region)
    devices = initialize_devices(args.devices)
    stats   = Stats()

    def handle_exit(sig, frame):
        print("\n\n  Interrupted by user.")
        stats.print_summary()
        sys.exit(0)

    signal.signal(signal.SIGINT, handle_exit)
    signal.signal(signal.SIGTERM, handle_exit)

    if not args.dry_run:
        try:
            client.describe_stream_summary(StreamName=args.stream)
        except ClientError as e:
            print(f"Cannot connect to stream '{args.stream}': {e.response['Error']['Message']}")
            print("Check stream name, region, and IAM permissions.")
            sys.exit(1)

    interval     = 1.0 / args.rate
    batch_size   = min(500, args.rate)
    start_time   = time.time()
    last_report  = start_time
    batch_buffer = []

    print("  Streaming... (Ctrl+C to stop)\n")

    while True:
        if args.duration > 0 and (time.time() - start_time) >= args.duration:
            print("\n  Duration reached.")
            break

        tick_start = time.time()
        device     = random.choice(devices)
        reading    = generate_reading(device)
        anomaly    = 1 if reading["is_anomaly"] else 0

        if args.mode == "single":
            if args.dry_run:
                success = dry_run_single(reading)
            else:
                success = put_single(client, args.stream, reading)
            stats.report(1 if success else 0, 0 if success else 1, anomaly)

            if not args.dry_run and reading["is_anomaly"]:
                print(f"  ANOMALY | {reading['device_id']} | "
                      f"{reading['device_type']} | {reading['value']} {reading['unit']}")

            elapsed = time.time() - tick_start
            sleep   = interval - elapsed
            if sleep > 0:
                time.sleep(sleep)

        else:
            batch_buffer.append(reading)

            if len(batch_buffer) >= batch_size:
                anomalies_in_batch = sum(1 for r in batch_buffer if r["is_anomaly"])
                if args.dry_run:
                    sent, failed = dry_run_batch(batch_buffer)
                else:
                    sent, failed = put_batch(client, args.stream, batch_buffer)
                stats.report(sent, failed, anomalies_in_batch)

                if not args.dry_run and anomalies_in_batch:
                    print(f"  {anomalies_in_batch} anomaly/anomalies in last batch")

                batch_buffer = []
                elapsed = time.time() - tick_start
                sleep   = 1.0 - elapsed
                if sleep > 0:
                    time.sleep(sleep)

        now = time.time()
        if now - last_report >= 10:
            elapsed = now - start_time
            rps     = stats.sent / elapsed if elapsed > 0 else 0
            print(f"  [{elapsed:>6.1f}s] Sent: {stats.sent:>8,} | "
                  f"Failed: {stats.failed:>4} | "
                  f"Anomalies: {stats.anomalies:>4} | "
                  f"~{rps:>6.0f} rec/s")
            last_report = now

    if batch_buffer:
        if args.dry_run:
            sent, failed = dry_run_batch(batch_buffer)
        else:
            sent, failed = put_batch(client, args.stream, batch_buffer)
        stats.report(sent, failed, 0)

    stats.print_summary()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Kinesis IoT Sensor Data Producer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python producer.py --stream my-iot-stream
  python producer.py --stream my-iot-stream --rate 1200
  python producer.py --stream my-iot-stream --mode single --rate 10
  python producer.py --stream my-iot-stream --duration 300

  Dry-run (no AWS credentials needed):
  python producer.py --stream my-iot-stream --dry-run
  python producer.py --stream my-iot-stream --dry-run --mode single --rate 2
        """,
    )

    parser.add_argument("--stream",   required=True,               help="Kinesis Data Stream name")
    parser.add_argument("--region",   default="us-east-1",         help="AWS region (default: us-east-1)")
    parser.add_argument("--rate",     type=int, default=100,        help="Target records per second (default: 100)")
    parser.add_argument("--mode",     choices=["single", "batch"],  help="put_record or put_records (default: batch)", default="batch")
    parser.add_argument("--devices",  type=int, default=10,         help="Number of simulated IoT devices (default: 10)")
    parser.add_argument("--duration", type=int, default=0,          help="Seconds to run (default: 0 = until Ctrl+C)")
    parser.add_argument("--dry-run",  action="store_true",          help="Print records to terminal only, no AWS calls")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.dry_run and args.rate == 100:
        args.rate = 2
    run_producer(args)
