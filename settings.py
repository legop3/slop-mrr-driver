"""Persistent settings and local model lifecycle."""
import asyncio
import base64
import io
import json
import re
import time
from urllib.parse import urlsplit

import aiohttp
from PIL import Image

DEFAULTS={
    "mrr_url":"","nickname":"SlopDriver","cookie_user_id":"","admin_token":"",
    "model":"qwen3-vl:4b-instruct","num_ctx":4096,"max_speed":0,
    "require_cliff":True,"require_bump":True,"light_bump_limit":900,
    "video_mode":"auto","ui_password":"",
    "auto_connect":True,"run_mode":"drive","mission_goal":"Be an independent MRR player. Choose your own activities, explore, and socialize.",
}
RECOMMENDED=[
    {"name":"qwen3-vl:4b-instruct","label":"Qwen3-VL 4B Instruct","detail":"Recommended for RTX 2060 6 GB"},
    {"name":"qwen3-vl:2b-instruct","label":"Qwen3-VL 2B Instruct","detail":"Lower memory / faster, less capable"},
]
def model_name(value):
    if not isinstance(value,str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,159}",value) or ".." in value:
        raise ValueError("Invalid model name")
    if ":" not in value.rsplit("/",1)[-1]: value+=":latest"
    return value

def validate_settings(changes,current):
    if not isinstance(changes,dict) or set(changes)-set(DEFAULTS):
        raise ValueError("Unknown settings")
    c={**current,**changes}
    for k,limit in (("mrr_url",500),("nickname",32),("cookie_user_id",35),("admin_token",2048),("ui_password",128)):
        if not isinstance(c[k],str) or len(c[k])>limit or any(ord(x)<32 for x in c[k]):
            raise ValueError("Invalid "+k)
        if k not in ("ui_password","admin_token"): c[k]=c[k].strip()
    c["mrr_url"]=c["mrr_url"].rstrip("/")
    if c["mrr_url"]:
        u=urlsplit(c["mrr_url"])
        if u.scheme not in ("http","https") or not u.hostname or u.username or u.password or u.query or u.fragment or u.path:
            raise ValueError("MRR URL must be an http(s) server origin, without a path or credentials")
        try: u.port
        except ValueError: raise ValueError("Invalid MRR port")
    if not c["nickname"]: raise ValueError("Nickname is required")
    if c["cookie_user_id"] and not re.fullmatch(r"cu_[a-f0-9]{32}",c["cookie_user_id"]):
        raise ValueError("Cookie identity must be cu_ followed by 32 lowercase hex characters")
    c["model"]=model_name(c["model"])
    for k,lo,hi in (("num_ctx",2048,8192),("max_speed",0,500),("light_bump_limit",1,4095)):
        if type(c[k]) is not int or not lo<=c[k]<=hi: raise ValueError(f"{k} must be an integer from {lo} to {hi}")
    if c["run_mode"] not in ("drive","observe","paused"): raise ValueError("Invalid run mode")
    if not isinstance(c["mission_goal"],str) or len(c["mission_goal"])>600: raise ValueError("Invalid mission goal")
    for k in ("require_cliff","require_bump","auto_connect"):
        if type(c[k]) is not bool: raise ValueError("Invalid "+k)
    if c["video_mode"] not in ("auto","snapshots"): raise ValueError("Invalid camera mode")
    return c

class ModelManager:
    def __init__(self,driver):
        self.d=driver
        self.available=False
        self.error=""
        self.tags=[]
        self.running=[]
        self.residency=None
        self.job=None
        self.task=None
        self.inference_lock=asyncio.Lock()
    @property
    def busy(self):
        return self.task is not None and not self.task.done()
    def installed(self,name):
        return any(x.get("name")==name or x.get("model")==name for x in self.tags)
    def status(self):
        return {"available":self.available,"error":self.error,"installed":self.tags,
                "running":self.running,"selected_installed":self.installed(self.d.model),
                "recommended":RECOMMENDED,"busy":self.busy,"job":self.job}
    async def request(self,method,path,payload=None,timeout=10):
        async with self.d.http.request(method,self.d.ollama+path,json=payload,timeout=aiohttp.ClientTimeout(total=timeout)) as r:
            if r.status>=400: raise RuntimeError((await r.text())[:400])
            if r.content_length==0: return {}
            return await r.json(content_type=None)
    async def refresh(self):
        try:
            tags=await self.request("GET","/api/tags")
            self.tags=tags.get("models",[])
            ps=await self.request("GET","/api/ps")
            self.running=ps.get("models",[])
            selected=next((x for x in self.running if x.get("name")==self.d.model or x.get("model")==self.d.model),None)
            resident={"model":self.d.model,"loaded":selected is not None}
            if selected is not None:
                resident.update({k:selected.get(k) for k in ("size","size_vram","context_length")})
            if resident!=self.residency:
                self.residency=resident
                self.d.event("model_residency",**resident)
            self.available=True; self.error=""
        except Exception as e:
            self.available=False; self.error=str(e)[:300]
    async def monitor(self):
        while True:
            await self.refresh()
            await asyncio.sleep(3)
    async def select(self,name):
        name=model_name(name)
        if self.busy: raise ValueError("Finish the model operation first")
        if not self.installed(name): raise ValueError("Model is not downloaded")
        info=await self.request("POST","/api/show",{"model":name})
        if "vision" not in info.get("capabilities",[]): raise ValueError("Choose a model with vision support")
        await self.d.stop("Model changed")
        self.d.persist_model(name)
    async def start(self,kind,name):
        if self.busy: raise ValueError("A model operation is already running")
        name=model_name(name)
        if not self.available: raise ValueError("Local Ollama service is starting or unavailable")
        if kind in ("test","delete") and not self.installed(name): raise ValueError("Model is not installed")
        await self.d.stop("Model operation")
        self.job={"kind":kind,"model":name,"state":"running","message":"Waiting for inference to finish",
                  "completed":0,"total":0,"percent":None}
        self.task=asyncio.create_task(self.run(kind,name))
    async def cancel(self):
        if self.busy:
            self.task.cancel()
            await asyncio.gather(self.task,return_exceptions=True)
            if self.job and self.job["state"]=="running": self.job.update(state="cancelled",message="Cancelled")
    async def run(self,kind,name):
        try:
            async with self.inference_lock:
                if kind=="pull":
                    await self.pull(name)
                    info=await self.request("POST","/api/show",{"model":name})
                    if "vision" not in info.get("capabilities",[]): raise ValueError("Downloaded, but this model has no vision support")
                    self.d.persist_model(name)
                    self.job.update(message="Downloaded and selected")
                elif kind=="delete":
                    await self.request("DELETE","/api/delete",{"model":name})
                    self.job.update(message="Model removed")
                elif kind=="test": await self.test(name)
                else: raise ValueError("Unknown model operation")
            self.job.update(state="success")
            self.d.event("model",operation=kind,model=name,status="success")
        except asyncio.CancelledError:
            self.job.update(state="cancelled",message="Cancelled")
            raise
        except Exception as e:
            self.job.update(state="error",message=str(e)[:500])
            self.d.event("model",operation=kind,model=name,status="error")
        finally:
            await self.refresh()
    async def pull(self,name):
        self.job.update(message="Contacting model registry")
        layers={}
        async with self.d.http.post(self.d.ollama+"/api/pull",json={"model":name,"stream":True},
                timeout=aiohttp.ClientTimeout(total=None,sock_connect=15,sock_read=180)) as r:
            if r.status>=400: raise RuntimeError((await r.text())[:400])
            success=False
            async for line in r.content:
                if not line.strip(): continue
                x=json.loads(line)
                if x.get("error"): raise RuntimeError(x["error"])
                if x.get("digest") and x.get("total"):
                    layers[x["digest"]]=(x.get("completed",0),x["total"])
                completed=sum(v[0] for v in layers.values())
                total=sum(v[1] for v in layers.values())
                self.job.update(message=x.get("status","Downloading"),completed=completed,total=total,
                                percent=round(100*completed/total,1) if total else None)
                success=x.get("status")=="success"
            if not success: raise RuntimeError("Download stream ended before completion")
        self.job.update(message="Download complete",percent=100)
    async def test(self,name):
        self.job.update(message="Checking model capabilities")
        info=await self.request("POST","/api/show",{"model":name})
        if "vision" not in info.get("capabilities",[]): raise RuntimeError("This model does not advertise vision support")
        im=Image.new("RGB",(128,128),(240,20,20))
        b=io.BytesIO();im.save(b,format="PNG")
        self.job.update(message="Running a real image inference")
        start=time.monotonic()
        answer=await self.request("POST","/api/chat",{"model":name,"stream":False,"keep_alive":"5m",
            "options":{"num_ctx":self.d.ctx,"num_predict":24,"temperature":0},
            "messages":[{"role":"user","content":"What is the dominant color in this image? Answer in one word.",
                "images":[base64.b64encode(b.getvalue()).decode()]}]},timeout=180)
        result=answer.get("message",{}).get("content","").strip()
        if "red" not in result.lower(): raise RuntimeError("Image test returned: "+result[:150])
        self.job.update(message="Vision smoke test passed",response=result[:150],elapsed_ms=round((time.monotonic()-start)*1000))
