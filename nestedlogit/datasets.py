"""Data for the guide and the tutorials."""
import pathlib

import pandas as pd


def load_travel():
    """
    How 210 people travelled between Sydney, Canberra and Melbourne, not on
    business, in 1987. DataFrame with a row for each person and mode.

    individual: number of the person, 1 to 210.
    mode: air, train, bus or car.
    choice: 1 for the mode that the person took, 0 for the others.
    ttme: waiting time at the terminal in minutes, 0 for the car.
    invc: cost of the trip in dollars.
    invt: time on the way in minutes.
    gc: generalized cost in dollars: invc, plus invt times its value.
    hinc: household income in thousands of dollars.
    psize: number of people travelling together.

    Air, train and bus travellers were sampled more often than car
    travellers, so shares in the table are not those of the market.

    Source: W. H. Greene and D. A. Hensher (1997), Table F18.2 of Greene,
    Econometric Analysis, 7th edition. The data are in the public domain.
    """
    return pd.read_csv(pathlib.Path(__file__).with_name("travel.csv"))
