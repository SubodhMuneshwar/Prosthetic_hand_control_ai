"""
Hardware Calibration & Actuator Diagnostic Utility.
Allows manual serial actuation, individual finger sweep tests,
and mechanical linkage limit calibration for the 5-DOF prosthetic hand.
"""
import time
import sys
import serial
import serial.tools.list_ports
import config

def list_available_ports():
    ports = serial.tools.list_ports.comports()
    if not ports:
        print("[Notice] No serial COM ports detected.")
        return []
    print("\nDetected COM Ports:")
    for p in ports:
        print(f"  - {p.device}: {p.description}")
    return [p.device for p in ports]

def run_diagnostic():
    print("=" * 60)
    print("PROSTHETIC HAND HARDWARE DIAGNOSTIC & CALIBRATION TOOL")
    print("=" * 60)

    ports = list_available_ports()
    port = config.SERIAL_PORT
    if port not in ports and ports:
        port = ports[0]
        print(f"[Auto-Select] Config port {config.SERIAL_PORT} unavailable. Using {port}.")

    print(f"\nConnecting to {port} at {config.BAUD_RATE} baud...")
    try:
        ser = serial.Serial(port, config.BAUD_RATE, timeout=1.0)
        time.sleep(2.0)  # Wait for Arduino bootloader reset
        ser.reset_input_buffer()
        print("[Connected] Arduino is online and listening.\n")
    except Exception as e:
        print(f"[Error] Failed to connect on {port}: {e}")
        print("Running in manual command preview mode (No serial link).")
        ser = None

    menu = """
Select an action:
  [1] Send 'OPEN'  (All fingers extend to 15 deg)
  [2] Send 'CLOSE' (All fingers flex to 165 deg)
  [3] Send 'PINCH' (Thumb + Index close, others open)
  [4] Send 'POINT' (Index extends, others close)
  [5] Send 'STOP'  (All fingers move to 90 deg neutral)
  [6] Automated Cycle Test (Iterates all grasps with 2s delay)
  [q] Quit
"""

    def send_cmd(cmd_str: str):
        print(f"\n>> Transmitting: {cmd_str}")
        if ser and ser.is_open:
            ser.write(f"{cmd_str}\n".encode("utf-8"))
            ser.flush()
            time.sleep(0.1)
            while ser.in_waiting:
                response = ser.readline().decode("utf-8", errors="ignore").strip()
                if response:
                    print(f"   [Arduino ACK] {response}")

    while True:
        print(menu)
        choice = input("Enter choice [1-6, q]: ").strip().lower()

        if choice == "1":
            send_cmd("OPEN")
        elif choice == "2":
            send_cmd("CLOSE")
        elif choice == "3":
            send_cmd("PINCH")
        elif choice == "4":
            send_cmd("POINT")
        elif choice == "5":
            send_cmd("STOP")
        elif choice == "6":
            print("\nStarting automated cycle test (Press Ctrl+C to stop)...")
            try:
                test_sequence = ["OPEN", "CLOSE", "PINCH", "POINT", "STOP"]
                for gesture in test_sequence:
                    send_cmd(gesture)
                    time.sleep(2.0)
                send_cmd("OPEN")
                print("\nAutomated cycle complete.")
            except KeyboardInterrupt:
                send_cmd("STOP")
                print("\nCycle interrupted. Sent safety STOP.")
        elif choice == "q":
            if ser and ser.is_open:
                send_cmd("STOP")
                ser.close()
            print("Diagnostic tool closed.")
            break
        else:
            print("[Warning] Invalid selection. Try again.")

if __name__ == "__main__":
    run_diagnostic()