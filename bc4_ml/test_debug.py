import math

tdb = 24.0
tr = 24.0
vr = 0.1
rh = 50.0
met = 1.2
clo = 0.5

pa = rh * 10 * math.exp(16.6536 - 4030.183 / (tdb + 235.0))
print(f"pa = {pa:.2f}")

fcl = 1.0 + 0.15 * clo
m = met * 58.2
w = 0
tsk = 35.7 - 0.028 * m
print(f"m = {m:.1f}, tsk = {tsk:.2f}, fcl = {fcl:.3f}")

hc = 12.1 * math.sqrt(vr)
hc = max(hc, 2.38 * abs(tdb - tr) ** 0.25)
hr = 4.7
print(f"hc = {hc:.2f}, hr = {hr:.2f}")

tcl = (35.7 - 0.028 * m + clo * 0.155 * (hr * tr + hc * tdb)) / (1 + clo * 0.155 * (hr + hc))
print(f"tcl = {tcl:.2f}")

q_rad = fcl * hr * (tcl - tr)
q_conv = fcl * hc * (tcl - tdb)
c_res = 0.0014 * m * (34 - tdb)
e_res = 0.0173 * m * (5.87 - pa)
e_max = 0.001 * (5733 - 6.99 * m - pa)
e_req = 0.42 * (m - 58.2) if m > 58.2 else 0
e_sk = min(e_req, e_max) if e_max > 0 else 0
e_diff = 0.001 * (5733 - 6.99 * m - pa) * 0.06

print(f"q_rad = {q_rad:.2f}")
print(f"q_conv = {q_conv:.2f}")
print(f"c_res = {c_res:.2f}")
print(f"e_res = {e_res:.2f}")
print(f"e_sk = {e_sk:.2f}")
print(f"e_diff = {e_diff:.2f}")

hl = q_rad + q_conv + c_res + e_res + e_sk + e_diff
print(f"hl = {hl:.2f}")
print(f"m = {m:.2f}")
print(f"l = m - w - hl = {m - w - hl:.2f}")

pmv = (0.303 * math.exp(-0.036 * m) + 0.028) * (m - w - hl)
print(f"pmv = {pmv:.4f}")
