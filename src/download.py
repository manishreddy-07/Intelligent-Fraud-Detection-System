"""Download the cited public data for local research; do not commit raw data."""
from pathlib import Path
from urllib.request import urlretrieve
URL="https://www.openml.org/data/v1/download/1673544/creditcard.arff"
if __name__=="__main__":
    target=Path("data/raw/creditcard.arff")
    target.parent.mkdir(parents=True,exist_ok=True)
    part=target.with_suffix(".part")
    urlretrieve(URL,part)
    part.replace(target)
    print(target)
