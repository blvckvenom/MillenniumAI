"""diskgnn_captura.py: runs DiskGNN's training as its train_multi_thread.py ships it and keeps the model's
weights at the end of every epoch, so that our scoring script can evaluate them afterwards.

    python diskgnn_captura.py --ejemplos <examples folder of the DiskGNN checkout> --ckpts <folder>
                              <the options of train_multi_thread.py>

This is how the accuracy of the July run (scored every fifth epoch, the figure the paper reports) was
obtained, made into a versioned script with its paths and sizes as options instead of constants:
- train_multi_thread.py is imported from the checkout, not copied or edited. Its __main__ block cannot be
  imported, so its argparse block is repeated here option by option, with the same defaults, and the two
  int() conversions that follow it (train_multi_thread.py:498-499); start() is then called as __main__
  calls it.
- The only change is a subclass of SAGE that observes. The loop calls model.train() at the top of every
  epoch (train_multi_thread.py:269), after its epoch clock starts; call n (counted from 0) therefore sees
  the weights at the end of epoch n-1, which are copied to the CPU and saved as ckpt_after_epNN.pt
  (about 1 MB). The weights after the last epoch are saved once start() returns. The forward pass, the
  optimizer, the threads and the reads are DiskGNN's own.
- The copy and the save at the top of an epoch fall inside that epoch's Epoch Time, as they did in July.

The options that do not belong to train_multi_thread.py come first and are removed before its parser
reads the rest, so a typo in one of its options fails exactly as it would fail there.
"""
import argparse
import os
import sys


def leer_propias(argv):
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--ejemplos", required=True)
    p.add_argument("--ckpts", required=True)
    propias, resto = p.parse_known_args(argv)
    return propias, resto


def parser_de_diskgnn():
    # train_multi_thread.py:477-495, the same options in the same order with the same defaults.
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batchsize", type=int, default=1024)
    parser.add_argument("--dataset", default="ogbn-products")
    parser.add_argument("--fanout", type=str, default="10,10,10")
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--model", type=str, default="SAGE")
    parser.add_argument("--dir", type=str, default="/nvme1n1/offgs_dataset")
    parser.add_argument("--cpu-cache-size", type=float, default=1e10)
    parser.add_argument("--gpu-cache-size", type=float, default=1e10)
    parser.add_argument("--blowup", type=float, default=-1)
    parser.add_argument("--num-epoch", type=int, default=3)
    parser.add_argument("--ratio", type=float, default=1)
    parser.add_argument("--log", type=str, default="logs/train_multi_thread.csv")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--log_every", type=int, default=1)
    return parser


def main(argv):
    propias, resto = leer_propias(argv)
    args = parser_de_diskgnn().parse_args(resto)
    ckpts = os.path.abspath(propias.ckpts)
    os.makedirs(ckpts, exist_ok=True)
    sys.path.insert(0, os.path.abspath(propias.ejemplos))

    import torch
    import train_multi_thread as tmt  # the checkout's file, unmodified

    estado = {"llamadas": 0, "modelo": None}

    def guardar(epoca):
        sd = {k: v.detach().cpu().clone() for k, v in estado["modelo"].state_dict().items()}
        destino = os.path.join(ckpts, "ckpt_after_ep%02d.pt" % epoca)
        torch.save(sd, destino + ".tmp")
        os.replace(destino + ".tmp", destino)
        print("[captura] ckpt_after_ep%02d guardado" % epoca, flush=True)

    class SAGEQueObserva(tmt.SAGE):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            estado["modelo"] = self

        def train(self, mode=True):
            if mode:
                n = estado["llamadas"]
                estado["llamadas"] += 1
                if n >= 1:
                    guardar(n - 1)
            return super().train(mode)

    tmt.SAGE = SAGEQueObserva
    print(args, flush=True)
    # train_multi_thread.py:498-499.
    args.cpu_cache_size = int(args.cpu_cache_size)
    args.gpu_cache_size = int(args.gpu_cache_size)
    tmt.start(args)
    if estado["modelo"] is not None and args.num_epoch > 0:
        guardar(args.num_epoch - 1)


if __name__ == "__main__":
    main(sys.argv[1:])
