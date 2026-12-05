import numpy as np, json
AD="/Volumes/SSD2T/tmp/h3_r02_dumps/algn_full_AC_cpu/"
ORA="/Volumes/SSD2T/tmp/h3_r02_dumps/taps_oracle2/"
def cos(a,b):
    a,b=np.ravel(a).astype(np.float64),np.ravel(b).astype(np.float64)
    return round(float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-30)),6)
f32=lambda p: np.fromfile(p,dtype=np.float32)
x0=f32(AD+"step0_denoise_input_latents_73728x1_f32.raw")
eng=f32(AD+"s0_pred_f32_73728x1_f32.raw")
ref=np.load("docs/evidence/h3_r08_maint_20261203/vel_refrope_arm_20261204.npy").ravel().astype(np.float32)
after=f32(AD+"s0_latent_after_euler_f32_73728x1_f32.raw")
ora=f32(ORA+"step1_velocity_pred_16_16_12_26_1_f32.raw")[:73728]
K=11.0/12.0
out={}
out["cos_vel_refrope_vs_engine_pred"]=cos(ref,eng)
out["cos_vel_engine_vs_oracle_v1"]=cos(eng,ora)
out["cos_vel_refrope_vs_oracle_v1"]=cos(ref,ora)
out["engine_euler_selfcheck_cos"]=cos(x0+K*eng,after)
out["cos_after_refrope_vs_after_oracle"]=cos(x0+K*ref,x0+K*ora)
out["normratio_vel_refrope_vs_engine"]=round(float(np.linalg.norm(ref)/np.linalg.norm(eng)),4)
out["normratio_vel_engine_vs_oracle"]=round(float(np.linalg.norm(eng)/np.linalg.norm(ora)),4)
engn=eng.reshape(24,3072); refr=ref.reshape(24,3072); oran=ora.reshape(24,3072)
out["perch_cos_ref_vs_eng"]=[round(float(engn[c]@refr[c]/(np.linalg.norm(engn[c])*np.linalg.norm(refr[c])+1e-30)),4) for c in range(24)]
out["euler_coeff"]="11/12 (preaudit-validated)"
json.dump(out,open("docs/evidence/h3_r08_maint_20261203/closure_velocity_euler_20261204.json","w"),indent=1)
print(json.dumps(out,indent=1)[:1400])
