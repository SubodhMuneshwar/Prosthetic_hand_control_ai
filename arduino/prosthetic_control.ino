/*
  Intelligent Prosthetic Hand Actuator Firmware
  Target: Arduino UNO R4 WiFi / Minima / Uno R3
  Baud Rate: 115200 bps
  Protocol: Newline-terminated ASCII string commands
*/

#include <Servo.h>

// --- PWM Pin Allocations ---
const int PIN_THUMB  = 9;
const int PIN_INDEX  = 10;
const int PIN_MIDDLE = 11;
const int PIN_RING   = 5;
const int PIN_PINKY  = 6;

// --- Servo Instances ---
Servo servoThumb;
Servo servoIndex;
Servo servoMiddle;
Servo servoRing;
Servo servoPinky;

// --- Mechanical Range Constraints (Degrees: 0 - 180) ---
// Fine-tune these bounds to match your hand linkage limits without stalling
const int THUMB_OPEN   = 15,  THUMB_CLOSED   = 165;
const int INDEX_OPEN   = 15,  INDEX_CLOSED   = 165;
const int MIDDLE_OPEN  = 15,  MIDDLE_CLOSED  = 165;
const int RING_OPEN    = 15,  RING_CLOSED    = 165;
const int PINKY_OPEN   = 15,  PINKY_CLOSED   = 165;

// Current and Target Joint Angles for Non-blocking Motion Profiling
int currentAngles[5] = {THUMB_OPEN, INDEX_OPEN, MIDDLE_OPEN, RING_OPEN, PINKY_OPEN};
int targetAngles[5]  = {THUMB_OPEN, INDEX_OPEN, MIDDLE_OPEN, RING_OPEN, PINKY_OPEN};

// Interpolation speed (milliseconds between single degree steps)
const int STEP_DELAY_MS = 10;

String inputBuffer = "";
bool commandReady = false;

void setup() {
  Serial.begin(115200);
  while (!Serial) { ; } // Wait for USB CDC connection on Uno R4

  // Attach servos to digital PWM pins
  servoThumb.attach(PIN_THUMB);
  servoIndex.attach(PIN_INDEX);
  servoMiddle.attach(PIN_MIDDLE);
  servoRing.attach(PIN_RING);
  servoPinky.attach(PIN_PINKY);

  // Initialize to safe OPEN position
  applyDirectPositions(THUMB_OPEN, INDEX_OPEN, MIDDLE_OPEN, RING_OPEN, PINKY_OPEN);
  Serial.println("SYSTEM_READY");
}

void loop() {
  readSerialInput();

  if (commandReady) {
    processCommand(inputBuffer);
    inputBuffer = "";
    commandReady = false;
  }

  // Non-blocking linear interpolation for smooth finger motion
  interpolateMotion();
}

// Non-blocking serial packet parser
void readSerialInput() {
  while (Serial.available() > 0) {
    char inChar = (char)Serial.read();
    if (inChar == '\n' || inChar == '\r') {
      if (inputBuffer.length() > 0) {
        commandReady = true;
      }
    } else {
      inputBuffer += inChar;
    }
  }
}

// Map high-level intent commands to target joint kinematics
void processCommand(String cmd) {
  cmd.trim();
  cmd.toUpperCase();

  if (cmd == "OPEN") {
    setTargetPositions(THUMB_OPEN, INDEX_OPEN, MIDDLE_OPEN, RING_OPEN, PINKY_OPEN);
    Serial.println("ACK: OPEN");
  } 
  else if (cmd == "CLOSE") {
    setTargetPositions(THUMB_CLOSED, INDEX_CLOSED, MIDDLE_CLOSED, RING_CLOSED, PINKY_CLOSED);
    Serial.println("ACK: CLOSE");
  } 
  else if (cmd == "PINCH") {
    // Thumb and Index closed together, other 3 fingers open
    setTargetPositions(THUMB_CLOSED, INDEX_CLOSED, MIDDLE_OPEN, RING_OPEN, PINKY_OPEN);
    Serial.println("ACK: PINCH");
  } 
  else if (cmd == "POINT") {
    // Index extended, thumb and other 3 fingers closed
    setTargetPositions(THUMB_CLOSED, INDEX_OPEN, MIDDLE_CLOSED, RING_CLOSED, PINKY_CLOSED);
    Serial.println("ACK: POINT");
  } 
  else if (cmd == "STOP") {
    // Neutral half-grasp safe position
    setTargetPositions(
      (THUMB_OPEN + THUMB_CLOSED) / 2,
      (INDEX_OPEN + INDEX_CLOSED) / 2,
      (MIDDLE_OPEN + MIDDLE_CLOSED) / 2,
      (RING_OPEN + RING_CLOSED) / 2,
      (PINKY_OPEN + PINKY_CLOSED) / 2
    );
    Serial.println("ACK: STOP/NEUTRAL");
  } 
  else {
    Serial.print("ERR: UNKNOWN_CMD (");
    Serial.print(cmd);
    Serial.println(")");
  }
}

void setTargetPositions(int t, int i, int m, int r, int p) {
  targetAngles[0] = constrain(t, 0, 180);
  targetAngles[1] = constrain(i, 0, 180);
  targetAngles[2] = constrain(m, 0, 180);
  targetAngles[3] = constrain(r, 0, 180);
  targetAngles[4] = constrain(p, 0, 180);
}

void applyDirectPositions(int t, int i, int m, int r, int p) {
  setTargetPositions(t, i, m, r, p);
  for (int j = 0; j < 5; j++) {
    currentAngles[j] = targetAngles[j];
  }
  servoThumb.write(currentAngles[0]);
  servoIndex.write(currentAngles[1]);
  servoMiddle.write(currentAngles[2]);
  servoRing.write(currentAngles[3]);
  servoPinky.write(currentAngles[4]);
}

void interpolateMotion() {
  static unsigned long lastStepTime = 0;
  if (millis() - lastStepTime < STEP_DELAY_MS) {
    return;
  }
  lastStepTime = millis();

  bool moved = false;
  for (int i = 0; i < 5; i++) {
    if (currentAngles[i] < targetAngles[i]) {
      currentAngles[i]++;
      moved = true;
    } else if (currentAngles[i] > targetAngles[i]) {
      currentAngles[i]--;
      moved = true;
    }
  }

  if (moved) {
    servoThumb.write(currentAngles[0]);
    servoIndex.write(currentAngles[1]);
    servoMiddle.write(currentAngles[2]);
    servoRing.write(currentAngles[3]);
    servoPinky.write(currentAngles[4]);
  }
}