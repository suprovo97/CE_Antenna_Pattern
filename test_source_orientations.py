import numpy as np
import gwinc
from gwinc import nb
from gwinc.ifo import CE2silica
from gwinc import const
from gwinc import Struct
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import pytest


def strain_response(F_Hz, Larm_m, theta_rad):
    """Displacement to strain response

    Eq. (42) of LIGO-T060237. See also Eq. (4) of PhysRevD.96.084004.
    The factor of 2 difference is due to PRD using a single arm (Eq. (6))

    Input:
      F_Hz: frequency vector [Hz]
      Larm_m: arm length [m]
      theta_rad: polar angle of source direction [rad]

    Returns:
      strain_tf: the complex response
    """
    ne = np.sin(theta_rad)
    sT = 2j * np.pi * F_Hz * Larm_m / const.c
    sTp = sT * (1 + ne)
    sTm = sT * (1 - ne)
    strain_tf = 0.5 * ((1 - np.exp(-sTm)) / sTm - np.exp(-2*sT) * (1 - np.exp(sTp)) / sTp)
    return strain_tf


class GeneralStrain(nb.Calibration):
    def calc(self):
        theta_rad = self.ifo.source_theta_deg * np.pi / 180
        Larm_m = self.ifo.Infrastructure.Length
        strain_tf = strain_response(self.freq, Larm_m, theta_rad)
        return 1 / np.abs(strain_tf)**2 / Larm_m**2


class CEsilica(CE2silica.CE2silica):
    calibrations = [
        GeneralStrain,
    ]


def test_general_angle(fpath_join, tpath_join, makegrid, axlabels):
    ifo_name = fpath_join('40km', 'cb', 'CE2silica.yaml')
    ifo = gwinc.load_budget(ifo_name).ifo
    ifo.source_theta_deg = 50
    F_Hz = np.geomspace(5, 6e3, 1000)
    B1 = gwinc.load_budget(ifo_name, freq=F_Hz)
    B2 = CEsilica(freq=F_Hz, ifo=ifo)
    tr1 = B1.run()
    tr2 = B2.run()
    B2.ifo.source_theta_deg = 5
    tr3 = B2.run()

    fig, ax = plt.subplots()
    ax.loglog(F_Hz, tr1.asd)
    ax.loglog(F_Hz, tr2.asd, ls='--')
    ax.loglog(F_Hz, tr3.asd, ls=':')
    makegrid(ax, F_Hz)
    axlabels(ax)
    fig.savefig(tpath_join('compare.pdf'))

IFOs = [
    '40km',
    '20km_cb',
    '20km_pm',
]


@pytest.mark.parametrize('ifo_name', IFOs)
def test_vary_angle(ifo_name, fpath_join, tpath_join, makegrid, axlabels, pprint):
    if ifo_name == '40km':
        ifo_path = fpath_join('40km/cb/CE2silica.yaml')
    elif ifo_name == '20km_cb':
        ifo_path = fpath_join('20km/cb/geom/CE2silica.yaml')
    elif ifo_name == '20km_pm':
        ifo_path = fpath_join('20km/pm/geom/CE2silica.yaml')

    F1_Hz = np.geomspace(5, 6e3, 1000)
    F2_Hz = np.linspace(1e3, 4e3, 1000)
    ifo = gwinc.load_budget(ifo_path).ifo
    budget = CEsilica(freq=F1_Hz, ifo=ifo)

    source_angles_deg = np.arange(0, 90, 10)
    # source_angles_deg = np.arange(0, 30, 10)
    # source_angles_deg = np.array([0, 30, 60, 80])
    # bb_strain = []
    # pm_strain = []
    fig_bb, ax_bb = plt.subplots()
    fig_pm, ax_pm = plt.subplots()
    for ai, angle_deg in enumerate(source_angles_deg):
        ifo.source_theta_deg = angle_deg
        bb_strain = budget.run(freq=F1_Hz, ifo=ifo).asd
        pm_strain = budget.run(freq=F2_Hz, ifo=ifo).asd
        ax_bb.loglog(F1_Hz, bb_strain, label=str(angle_deg))
        ax_pm.semilogy(F2_Hz, pm_strain, label=str(angle_deg))
    makegrid(ax_bb, F1_Hz)
    makegrid(ax_pm, F2_Hz)
    for ax in [ax_bb, ax_pm]:
        ax.legend()
        axlabels(ax)
    ax_pm.set_ylim(2e-25, 1e-23)
    ax_bb.set_ylim(1e-25, 1e-23)
    fig_bb.savefig(tpath_join('broad_band.pdf'))
    fig_pm.savefig(tpath_join('post_merger.pdf'))


# @pytest.mark.parametrize('sec_length', ['short', 'long'])
def test_compare_tunings(fpath_join, tpath_join, makegrid, axlabels, pprint):
    sec_length = 'short'
    ifo40    = gwinc.load_budget(fpath_join('40km/cb/CE2silica.yaml')).ifo
    ifo20_cb = gwinc.load_budget(fpath_join('20km/cb/geom/CE2silica.yaml')).ifo
    ifo20_pm = gwinc.load_budget(fpath_join('20km/pm/geom/CE2silica.yaml')).ifo
    F1_Hz = np.geomspace(5, 6e3, 1000)
    F2_Hz = np.linspace(1e3, 4e3, 1000)
    budget = CEsilica(freq=F1_Hz, ifo=ifo40)

    if sec_length == 'long':
        pprint('long')
        ifo40.Optics.SRM.CavityLength = 200
        ifo40.Optics.SRM.Transmittance = 0.02
        ifo20_pm.Optics.SRM.CavityLength = 90
        ifo20_pm.Optics.SRM.Transmittance = 0.0113
    elif sec_length == 'short':
        pprint('short')
    pprint('40 length', ifo40.Optics.SRM.CavityLength)
    pprint('40 trans', ifo40.Optics.SRM.Transmittance)
    pprint('20 length', ifo20_pm.Optics.SRM.CavityLength)
    pprint('20 trans', ifo20_pm.Optics.SRM.Transmittance)

    source_angles_deg = np.array([15, 30, 60])
    fig_bb, ax_bb = plt.subplots()
    fig_pm, ax_pm = plt.subplots()
    for ai, angle_deg in enumerate(source_angles_deg):
        c = 'C' + str(ai)

        def plot_angle(ifo, ifo_str, ls):
            style = dict(
                c=c,
                label=r'{:s} {:0.0f}$^\circ$'.format(ifo_str, angle_deg),
                ls=ls)
            ifo.source_theta_deg = angle_deg
            bb_strain = budget.run(freq=F1_Hz, ifo=ifo).asd
            pm_strain = budget.run(freq=F2_Hz, ifo=ifo).asd
            ax_bb.loglog(F1_Hz, bb_strain, **style)
            ax_pm.semilogy(F2_Hz, pm_strain, **style)

        plot_angle(ifo40, ifo_str='40 km', ls='-')
        plot_angle(ifo20_pm, ifo_str='20 km', ls='--')
    makegrid(ax_bb, F1_Hz)
    makegrid(ax_pm, F2_Hz)
    for ax in [ax_bb, ax_pm]:
        ax.set_title('Strain sensitivity for different source locations')
        ax.legend(ncol=3)
        axlabels(ax)

    ax_pm.set_yscale('linear')
    ax_pm.xaxis.set_major_formatter(
        FuncFormatter(lambda x, p: '{:0.1f}'.format(x * 1e-3)))
    ax_pm.yaxis.set_major_formatter(
        FuncFormatter(lambda x, p: '{:0.1f}'.format(x * 1e24)))
    # ax_pm.yaxis.set_minor_formatter(
    #     FuncFormatter(lambda x, p: '{:0.1f}'.format(x * 1e24)))

    ax_pm.set_ylabel('Strain noise [$10^{-24}$/Hz$^{1/2}$]')
    ax_pm.set_xlabel('Frequency [kHz]')

    ax_pm.set_ylim(2e-25, 1.8e-24)
    ax_bb.set_ylim(1e-25, 1e-23)
    fig_bb.savefig(tpath_join('broad_band.pdf'))
    fig_pm.savefig(tpath_join('post_merger.pdf'))
    fig_bb.savefig(tpath_join('broad_band.png'))
    fig_pm.savefig(tpath_join('post_merger.png'))
