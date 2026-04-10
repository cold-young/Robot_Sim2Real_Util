"""Quick UDP communication test with the real KISTAR hand robot.

Change robot_config.yaml to set the correct server IP and UDP port for your setup. This script will send a simple command and print the response, including latency and the number of values received.
"""

import socket
import sys
import time
import yaml
import numpy as np

def main():
    with open("config/robot_config.yaml") as f:
        cfg = yaml.safe_load(f)["robot_config"]

    server_ip = cfg["real_robot"]["server_ip"]
    udp_port = cfg["real_robot"]["udp_port"]

    print(f"Testing UDP communication with {server_ip}:{udp_port}")

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(2.0)

    try:
        sock.bind(("", udp_port))
        print(f"  Bound to local port {udp_port}")
    except OSError as e:
        print(f"  ERROR: Cannot bind to port {udp_port}: {e}")
        sock.close()
        sys.exit(1)

    # Send a simple zero-position command (16 zeros + "1,1\n")
    message = ",".join(["0"] * 16) + ",1,1\n"
    server_addr = (server_ip, udp_port)

    print(f"  Sending: {message.strip()}")

    for i in range(5):
        try:
            send_time = time.time()
            sock.sendto(message.encode(), server_addr)

            data, addr = sock.recvfrom(2048)
            recv_time = time.time()
            latency = (recv_time - send_time) * 1000

            response = data.decode().strip()
            tokens = response.split(",")
            n_values = len([t for t in tokens if t.strip()])

            print(f"  [{i+1}/5] Response: {n_values} values, latency: {latency:.1f}ms")

            if i == 0:
                # Print first 16 values (joint angles)
                ja = [float(t) for t in tokens[:16] if t.strip()]
                print(f"         Joint angles (first 16): {[f'{v:.1f}' for v in ja]}")
                print(f"         Total response length: {len(response)} chars")

            time.sleep(0.015)

        except socket.timeout:
            print(f"  [{i+1}/5] TIMEOUT - no response within 2s")
        except Exception as e:
            print(f"  [{i+1}/5] ERROR: {e}")

    sock.close()
    print("\nTest complete.")

if __name__ == "__main__":
    main()
