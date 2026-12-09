"""Presentation controls using the same Streamlit component protocol as the ROI."""
from pathlib import Path
import streamlit as st
import streamlit.components.v1 as components

_parameter=components.declare_component('isp_parameter',path=str(Path(__file__).with_name('parameter_component')))


def parameter(label,minimum,maximum,default,step,key):
    value=st.session_state.setdefault(key,default)
    def receive():
        incoming=st.session_state.get(key+'_component')
        if isinstance(incoming,(float,int)) and minimum<=incoming<=maximum:
            st.session_state[key]=float(incoming)
    _parameter(label=label,min=minimum,max=maximum,value=value,reset=default,step=step,
               default=value,key=key+'_component',on_change=receive)
    return st.session_state[key]


def reset_parameters(values):
    for key,value in values.items():
        st.session_state[key]=value
