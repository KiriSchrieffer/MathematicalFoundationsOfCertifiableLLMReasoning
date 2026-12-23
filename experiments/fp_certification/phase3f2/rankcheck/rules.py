"""Declarative contract shared with untrusted encoders. No arithmetic or solver."""
MAGIC=b"F2WRAW1\0"
MATRICES="EPQKVOU"
SCHEMA="FC2.1"
GRAPH="max-strict-last-low-prefix-rn32-even-gradual-lfold-nofma-crsqrt-crexp-ordered"
KERNEL="s1-paired-floor44-forward16-reverse16-proofshift31-fixed-peak"
LANGUAGE="rank-named-free-order-uniform-cuts-independent-roots-v1"
AXIS="match-two-lows-directed-axes-arbitrary-subsets-internal-nodes"
PANELS=((4,64,32),(5,64,32),(10,64,32),(20,64,32),(10,128,32))
RAW_LIMIT=2**20
FILE_LIMIT=128*2**20
LINE_LIMIT=8*2**20
INFLATE_LIMIT=8*2**20
EXTRA_LIMIT=16*2**20
MAX_WORDS=1<<22
MAX_STATES=200000
MAX_STATE_TOTAL=1<<22
MAX_POINTS=128
MAX_UNDECIDED=65536
MAX_TYPES=16384
MAX_OPEN_ROOTS=2048
MAX_STEPS=1<<20
MAX_WORK=250_000_000
MAX_NODES=200000
MAX_FRONTIER=2048
MAX_ITEM=2**128-1
LIMITS=(MAX_WORDS,MAX_STATES,MAX_STATE_TOTAL,MAX_POINTS,MAX_UNDECIDED,MAX_TYPES,MAX_OPEN_ROOTS)
MODES=("trace","sufficient","min","sym","all")
# In a mandatory version change for any change to formulae, meanings or limits,
# bind both the algorithm profile and claims. SHA256 binds bytes, not authorship.
