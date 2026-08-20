"""
Serial Communication Controller for Prosthetic Hand.
Manages USB serial connection to Arduino, dispatches debounced kinematic
commands, and provides non-blocking error recovery.
"""
import time
import serial
import serial.tools.list_ports

class ArduinoSerialController:
    def __init__(self, port: str = "COM3", baud_rate: int = 115200, enabled: bool = False):
        self.port = port
        self.baud_rate = baud_rate
        self.enabled = enabled
        self.serial_conn = None
        self.last_sent_command = None
        self.last_sent_time = 0.0

        if self.enabled:
            self.connect()

    def connect(self):
        """Scans available ports and connects to the microcontroller."""
        try:
            available_ports = [p.device for p in serial.tools.list_ports.comports()]
            if self.port not in available_ports:
                print(f"[Serial Warning] Port {self.port} not detected. Available: {available_ports}")
                print("[Serial] Running in Emulation Mode (Commands logged to console).")
                self.serial_conn = None
                return

            self.serial_conn = serial.Serial(self.port, self.baud_rate, timeout=0.1)
            time.sleep(2.0)  # Wait 2 seconds for Arduino auto-reset cycle to complete
            self.serial_conn.reset_input_buffer()
            self.serial_conn.reset_output_buffer()
            print(f"[Serial Connected] Arduino online at {self.port} ({self.baud_rate} baud)")
        except Exception as e:
            print(f"[Serial Error] Connection failed on {self.port}: {e}")
            self.serial_conn = None

    def send_command(self, command: str, debounce_sec: float = 0.5) -> bool:
        """
        Dispatches an ASCII command (e.g., 'OPEN\\n') with debounce protection.
        Returns True if command was dispatched, False if debounced or skipped.
        """
        current_time = time.time()

        # Reject identical commands sent within the debounce cooldown window
        if command == self.last_sent_command and (current_time - self.last_sent_time) < debounce_sec:
            return False

        self.last_sent_command = command
        self.last_sent_time = current_time

        formatted_msg = f"{command.strip().upper()}\n"

        if self.enabled and self.serial_conn and self.serial_conn.is_open:
            try:
                self.serial_conn.write(formatted_msg.encode("utf-8"))
                self.serial_conn.flush()
                print(f"[Hardware TX -> Arduino] {command}")
                return True
            except (serial.SerialException, serial.SerialTimeoutException) as e:
                print(f"[Serial Error] Write failed: {e}")
                self.serial_conn = None
                return False
        else:
            # Console emulation when running without hardware
            print(f"[Emulated TX] {command}")
            return True

    def close(self):
        """Sends safe STOP command and releases the serial port."""
        if self.serial_conn and self.serial_conn.is_open:
            try:
                self.serial_conn.write(b"STOP\n")
                self.serial_conn.flush()
                self.serial_conn.close()
                print("[Serial] Disconnected cleanly.")
            except Exception:
                pass