
import numpy as np
AD="/Volumes/SSD2T/tmp/h3_r02_dumps/algn_full_AC_cpu/"
ORA="/Volumes/SSD2T/tmp/h3_r02_dumps/taps_oracle2/"
N=73728
cos=lambda a,b: float(np.ravel(a)@np.ravel(b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-30))
mr=np.fromfile(AD+"s0_model_raw_f32_73728x1_f32.raw",dtype=np.float32)
import glob
pf=glob.glob(AD+"s0_pred*")
print("pred tap:",pf)
sp=np.fromfile(pf[0],dtype=np.float32)
ora=np.fromfile(ORA+"step1_velocity_pred_16_16_12_26_1_f32.raw",dtype=np.float32)
ov=ora[:N]
print("cos(s0_pred, model_raw)=",round(cos(sp,mr),4))
print("cos(s0_pred, oracle_v1)=",round(cos(sp,ov),4))
print("cos(model_raw, oracle_v1)=",round(cos(mr,ov),4))
print("norm sp/mr=",round(float(np.linalg.norm(sp)/np.linalg.norm(mr)),4))
