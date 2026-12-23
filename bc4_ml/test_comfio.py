import traceback
try:
    import comfio
    print("OK:", dir(comfio))
except Exception:
    traceback.print_exc()
