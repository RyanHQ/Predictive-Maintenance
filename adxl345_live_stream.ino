// ADXL345 -> ESP32 continuous stream for live dashboard.
// ESP32 awaits a START command to prevent losing data while Python connects.
// Sensor: 3V3, GND, SDA=GPIO21, SCL=GPIO22. Baud 921600.
#include <Wire.h>
#define SDA_PIN 21
#define SCL_PIN 22
const uint32_t BAUD = 921600;
uint8_t addr = 0;
bool streaming = false;
uint32_t n=0;

bool writeReg(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(addr);Wire.write(reg);Wire.write(val);
  return Wire.endTransmission()==0;
}
int readReg(uint8_t reg) {
  Wire.beginTransmission(addr);Wire.write(reg);
  if(Wire.endTransmission(false)!=0)return -1;
  if(Wire.requestFrom(addr,(uint8_t)1)!=1)return -1;
  return Wire.read();
}
bool readXYZ(int16_t &x, int16_t &y, int16_t &z) {
  Wire.beginTransmission(addr);Wire.write(0x32);
  if(Wire.endTransmission(false)!=0)return false;
  if(Wire.requestFrom(addr,(uint8_t)6)!=6)return false;
  uint8_t xl=Wire.read(),xh=Wire.read(),yl=Wire.read(),yh=Wire.read(),zl=Wire.read(),zh=Wire.read();
  x=(int16_t)((xh<<8)|xl);y=(int16_t)((yh<<8)|yl);z=(int16_t)((zh<<8)|zl);
  return true;
}
void setup() {
  Serial.begin(BAUD);delay(400);
  Wire.begin(SDA_PIN,SCL_PIN);Wire.setClock(400000);
  for(uint8_t a : {0x53,0x1D}) {
    Wire.beginTransmission(a);
    if(Wire.endTransmission()==0){addr=a;break;}
  }
  if(!addr || readReg(0x00)!=0xE5){Serial.println("# ADXL345 NOT FOUND");return;}
  writeReg(0x2D,0x00);   // standby
  writeReg(0x31,0x08);   // full resolution +/- 2 g
  writeReg(0x2C,0x0D);   // 800 Hz ODR
  writeReg(0x38,0x00);   // FIFO bypass
  writeReg(0x2D,0x08);   // measurement mode
  Serial.println("# READY ADXL345 800Hz. Send START.");
}
void loop() {
  if(!addr){delay(500);return;}
  if(Serial.available()){
    String cmd=Serial.readStringUntil('\n');cmd.trim();
    if(cmd=="START"){
      streaming=true;n=0;
      Serial.println("# STREAM STARTED");
    }else if(cmd=="STOP"){
      streaming=false;Serial.println("# STREAM STOPPED");
    }
  }
  if(!streaming){delay(10);return;}
  // DATA_READY bit; this demo is not a certified lost-sample timing measurement.
  int status=readReg(0x30);
  if(status<0 || !(status & 0x80)){delayMicroseconds(80);return;}
  int16_t x,y,z;
  if(!readXYZ(x,y,z))return;
  uint32_t t=micros();
  Serial.print(t);Serial.print(',');
  Serial.print(x*0.00390625f,4);Serial.print(',');
  Serial.print(y*0.00390625f,4);Serial.print(',');
  Serial.println(z*0.00390625f,4);
  n++;
}
