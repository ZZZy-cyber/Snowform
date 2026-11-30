import bpy, os
def configure(s):
    backend=os.environ.get("FROZEN_DEVICE","CPU")
    if backend!="CPU":
        p=bpy.context.preferences.addons["cycles"].preferences;p.compute_device_type=backend;p.refresh_devices()
        enabled=[d for d in p.devices if d.type==backend]
        if not enabled:raise RuntimeError("Requested Cycles backend unavailable: "+backend)
        for d in p.devices:d.use=(d.type==backend)
        print("Local path tracer:",[d.name for d in enabled],flush=True)
        s.cycles.device='GPU'
    else:s.cycles.device='CPU'

