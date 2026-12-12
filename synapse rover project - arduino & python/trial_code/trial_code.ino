
#include <SoftwareSerial.h>
#include <DHT.h>

#include <Servo.h>

Servo myServo;
int servoAngle = 90;  // Start at center

// =====================================================
// PINS — DO NOT CHANGE
// =====================================================

// Motor driver
const int IN1 = 2;
const int IN2 = 3;
const int IN3 = 4;
const int IN4 = 5;

// Buzzer
const int BUZZER_PIN = 7;

// DHT11
const int DHT_PIN = 10;

// Ultrasonic
const int TRIG_PIN = 11;
const int ECHO_PIN = 12;

// Sensors
const int MQ_AO = A0;
const int MOIST_AO = A1;

// HC-05
// HC-05 TX -> Arduino A4
// HC-05 RX <- Arduino A5 through voltage divider
SoftwareSerial bt(A4, A5);

DHT dht(DHT_PIN, DHT11);


// =====================================================
// MOTOR SETTINGS
// =====================================================

const bool INVERT_LEFT  = false;
const bool INVERT_RIGHT = true;


// =====================================================
// MOTOR FUNCTIONS
// =====================================================

void leftMotor(int dir) {

  if (INVERT_LEFT) {
    dir = -dir;
  }

  if (dir > 0) {
    digitalWrite(IN1, HIGH);
    digitalWrite(IN2, LOW);
  }
  else if (dir < 0) {
    digitalWrite(IN1, LOW);
    digitalWrite(IN2, HIGH);
  }
  else {
    digitalWrite(IN1, LOW);
    digitalWrite(IN2, LOW);
  }
}


void rightMotor(int dir) {

  if (INVERT_RIGHT) {
    dir = -dir;
  }

  if (dir > 0) {
    digitalWrite(IN3, HIGH);
    digitalWrite(IN4, LOW);
  }
  else if (dir < 0) {
    digitalWrite(IN3, LOW);
    digitalWrite(IN4, HIGH);
  }
  else {
    digitalWrite(IN3, LOW);
    digitalWrite(IN4, LOW);
  }
}


void stopMotors() {
  leftMotor(0);
  rightMotor(0);
}


// =====================================================
// MOVEMENT
// =====================================================

void moveRover(char c) {

  if (c == 'W') {
    leftMotor(1);
    rightMotor(1);
  }

  else if (c == 'S') {
    leftMotor(-1);
    rightMotor(-1);
  }

  else if (c == 'A') {
    leftMotor(1);
    rightMotor(-1);
  }

  else if (c == 'D') {
    leftMotor(-1);
    rightMotor(1);
  }

  else if (c == 'X') {
    stopMotors();
  }
}


// =====================================================
// ULTRASONIC
// =====================================================

float getDistance() {

  digitalWrite(TRIG_PIN, LOW);
  delayMicroseconds(2);

  digitalWrite(TRIG_PIN, HIGH);
  delayMicroseconds(10);

  digitalWrite(TRIG_PIN, LOW);

  long duration = pulseIn(ECHO_PIN, HIGH, 25000);

  if (duration == 0) {
    return 999;
  }

  float distance = duration * 0.0343 / 2.0;

  if (distance < 2) {
    return 999;
  }

  return distance;
}


// =====================================================
// SEND SENSOR DATA
// =====================================================

void sendSensorData() {

  float temperature = dht.readTemperature();
  float humidity = dht.readHumidity();

  int gas = analogRead(MQ_AO);
  int moisture = analogRead(MOIST_AO);

  float distance = getDistance();

  // Format:
  // DATA,temp,humidity,gas,moisture,distance

  bt.print("DATA,");
  bt.print(temperature, 1);
  bt.print(",");

  bt.print(humidity, 1);
  bt.print(",");

  bt.print(gas);
  bt.print(",");

  bt.print(moisture);
  bt.print(",");

  bt.println(distance, 1);
}


// =====================================================
// SETUP
// =====================================================


void setServoAngle(int angle) {
  servoAngle = constrain(angle, 0, 180);
  myServo.write(servoAngle);
}


void setup() {
  
  myServo.attach(9);
  myServo.write(servoAngle);
  pinMode(IN1, OUTPUT);
  pinMode(IN2, OUTPUT);
  pinMode(IN3, OUTPUT);
  pinMode(IN4, OUTPUT);

  pinMode(BUZZER_PIN, OUTPUT);

  pinMode(TRIG_PIN, OUTPUT);
  pinMode(ECHO_PIN, INPUT);

  digitalWrite(BUZZER_PIN, LOW);

  stopMotors();

  dht.begin();

  // HC-05
  bt.begin(9600);
}


// =====================================================
// MAIN LOOP
// =====================================================


void loop() {

  while (bt.available()) {

    char c = bt.read();

    // Convert lowercase to uppercase
    if (c >= 'a' && c <= 'z') {
      c -= 32;
    }

    // Movement commands
    if (c == 'W' ||
        c == 'A' ||
        c == 'S' ||
        c == 'D' ||
        c == 'X') {

      moveRover(c);
    }

    // Sensor request
    else if (c == 'R') {
      sendSensorData();
    }

    // Servo angle command: P followed by angle
    else if (c == 'P') {

      // Wait briefly for the angle digits
      unsigned long startTime = millis();

      while (!bt.available() &&
             millis() - startTime < 100) {
        // Wait for the remaining command
      }

      if (bt.available()) {
        int angle = bt.parseInt();
        setServoAngle(angle);
      }
    }
  }
}
