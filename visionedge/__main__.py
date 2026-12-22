import argparse
from . import __version__

def main():
    p=argparse.ArgumentParser(prog="visionedge")
    p.add_argument("--version",action="version",version=f"VisionEdge {__version__}")
    cmds=p.add_subparsers(dest="cmd",required=True)
    cmds.add_parser("prepare")
    tr=cmds.add_parser("train");tr.add_argument("--epochs",type=int,default=3);tr.add_argument("--batch",type=int,default=128);tr.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    serve=cmds.add_parser("serve");serve.add_argument("--port",type=int,default=8001)
    a=p.parse_args()
    if a.cmd=="prepare":
        from .data import prepare
        print("Verified dataset:",prepare())
    elif a.cmd=="train":
        from .train import train
        train(a.epochs,a.batch,a.device)
    else:
        from .server import serve
        serve(a.port)

if __name__=="__main__":
    main()
