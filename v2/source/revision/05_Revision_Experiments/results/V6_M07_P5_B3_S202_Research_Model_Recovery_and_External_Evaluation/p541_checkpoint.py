"""Atomic operation checkpoints with a persistent, charged-before-call ledger."""
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os

import joblib


def encoded(obj):
    return json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()


def stamp():
    return datetime.now(timezone.utc).isoformat()


def atomic(path, bytes_):
    temporary=path.with_suffix(path.suffix+'.tmp')
    with temporary.open('wb') as stream:
        stream.write(bytes_)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


class OperationStore:
    """A started operation consumes one unit even if the caller never returns."""

    def __init__(self,root,identity,caps):
        self.root,self.identity,self.caps=root,identity,tuple(caps)
        self.path=root/'fit_operations.json'
        self.cache=root/'Operation_Checkpoints'
        self.cache.mkdir(parents=True,exist_ok=True)
        self.cache_hits=0
        self.recovered=0
        saved=json.loads(self.path.read_bytes()) if self.path.exists() else dict(Identity=identity,Caps=list(caps),Events=[])
        if saved['Identity']!=identity or tuple(saved['Caps'])!=self.caps:
            raise ValueError('Operation ledger identity or budget differs from the frozen task')
        self.events=saved['Events']
        self.counts=Counter(event['Kind'] for event in self.events)
        self.by_operation={}
        for number,event in enumerate(self.events,1):
            if event['Attempt']!=number or event['Status'] not in {'Started','Interrupted','Failed','Completed'}:
                raise ValueError('Corrupt operation ledger chronology')
            self.by_operation[event['Kind'],event['Key']]=event
        if self.counts['Estimator']>self.caps[0] or sum(self.counts.values())>self.caps[1]:
            raise RuntimeError('Persisted operation ledger exceeds the authorized cap')

    def write(self):
        atomic(self.path,encoded(dict(Identity=self.identity,Caps=list(self.caps),Events=self.events))+b'\n')

    def checkpoint(self,event):
        return self.cache/f'{event["Attempt"]:04d}.checkpoint'

    def header(self,event):
        return {'Identity':self.identity,'Kind':event['Kind'],'Key':event['Key'],'Attempt':event['Attempt']}

    def open_checkpoint(self,event):
        path=self.checkpoint(event)
        document=path.read_bytes()
        metadata,separator,payload=document.partition(b'\n')
        if not separator:
            raise ValueError(f'Checkpoint checksum envelope missing: {path}')
        header=json.loads(metadata)
        expected=self.header(event)|{'Payload_SHA256':sha256(payload).hexdigest()}
        digest=sha256(document).hexdigest()
        pinned=event.get('Checkpoint_SHA256')
        if header!=expected or (pinned is not None and pinned!=digest):
            raise ValueError(f'Checkpoint checksum or operation identity differs: {path}')
        return joblib.load(BytesIO(payload)),digest

    def complete(self,event,digest):
        event.update(Status='Completed',Checkpoint_SHA256=digest,Completed_UTC=stamp())
        self.write()

    def operation(self,kind,key,compute):
        prior=self.by_operation.get((kind,key))
        if prior and (prior['Status']=='Completed' or (prior['Status']=='Started' and self.checkpoint(prior).is_file())):
            value,digest=self.open_checkpoint(prior)
            if prior['Status']=='Started':
                self.complete(prior,digest)
                self.recovered+=1
            self.cache_hits+=1
            return value
        if prior and prior['Status']=='Started':
            prior.update(Status='Interrupted',Finished_UTC=stamp(),Reason='No atomically committed checkpoint')
            self.write()
        if (sum(self.counts.values())+1>self.caps[1] or
                (kind=='Estimator' and self.counts['Estimator']+1>self.caps[0])):
            raise RuntimeError(f'Persistent task fit cap reached before {kind}')
        event=dict(Attempt=len(self.events)+1,Kind=kind,Key=key,Status='Started',Started_UTC=stamp())
        self.events.append(event)
        self.by_operation[kind,key]=event
        self.counts[kind]+=1
        self.write()
        try:
            value=compute()
            buffer=BytesIO()
            joblib.dump(value,buffer,compress=3)
            payload=buffer.getvalue()
            header=self.header(event)|{'Payload_SHA256':sha256(payload).hexdigest()}
            document=encoded(header)+b'\n'+payload
            atomic(self.checkpoint(event),document)
        except Exception as exc:
            event.update(Status='Failed',Finished_UTC=stamp(),Reason=f'{type(exc).__name__}: {exc}')
            self.write()
            raise
        self.complete(event,sha256(document).hexdigest())
        return value
