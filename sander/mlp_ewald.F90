! <compile=optimized>
#include "copyright.h"
#include "../include/dprec.fh"
#include "def_time.h"

module mlp_ewald
    subroutine qm2_energy(mlp_charge,natom, coords)

    ! qm2_energy calculates the energy of the QMMM system in KCal/mol and places 
    ! the answer in escf.

    !     Variables for qm-mm:
    !
    !     qmmm_struct%nquant          - Number of REAL qm atoms.
    !     coords: natom array of cartesian coordinates (Amber x array - only used occasionally,
    !                                                   most routines want qm_xcrd which is the coordinates
    !                                                   of the pair list.)
    !

    use qmmm_module, only : qmmm_nml,qmmm_struct, qm2_struct, qmewald, qm2_params, &
            qm2_rij_eqns, qm_gb, qmmm_mpi, qmmm_opnq, qmmm_scratch

    use qm2_pm6_hof_module
    use dh_correction_module, only : dh_correction
    use constants, only : EV_TO_KCAL, zero
    implicit none

    #ifdef MPI
    include 'mpif.h'
    integer :: ier
    #endif

    !Passed in
    integer, intent(in) :: natom
    _REAL_, intent(inout) :: mlp_charge(qmmm_struct%nquant_nlink)
    _REAL_, intent(in) :: coords(3*natom)

    !Local
    integer i
    _REAL_ ANGLE, HTYPE

    !Initialisations required on every call...
    qm2_struct%hmatrix = zero  !Note this zeros the entire array
    qmmm_struct%enuclr_qmqm = zero
    qmmm_struct%enuclr_qmmm = zero
    !End initialisations required on every call

    #ifndef SQM
    !==============================================
    !  Start Ewald Potential Calculation (non-scf)
    !==============================================
    !If qm_ewald is on calculate the potential at each QM atom due to the MM atoms
    if (qmmm_nml%qm_ewald>0) then
        call timer_start(TIME_QMMMEWALDENERGY)
        !Parallel
        call qm_ewald_mm_pot(qmmm_struct%qm_xcrd, qmmm_struct%qm_mm_pairs, qmmm_struct%qm_coords, natom, &
                qmmm_nml%qmmmrij_incore, qm2_rij_eqns%qmmmrijdata, &
                scaled_mm_charges, qmewald%kvec)
    #ifdef MPI
        if (qmmm_nml%qmtheory%DFTB) then
            !At present only the master thread does DFTB calculations so if we are doing DFTB
            !Then we need to reduce the mmpot array from it's current distributed form. Hopefully
            !this can go away once the DFTB is properly parallelized.
    # ifdef USE_MPI_IN_PLACE
            if (qmmm_mpi%commqmmm_master) then
            call mpi_reduce(MPI_IN_PLACE,qmewald%mmpot,qmmm_struct%nquant_nlink, &
                            MPI_DOUBLE_PRECISION,mpi_sum,0,qmmm_mpi%commqmmm,ier)
            else
            call mpi_reduce(qmewald%mmpot,0,qmmm_struct%nquant_nlink, &
                            MPI_DOUBLE_PRECISION,mpi_sum,0,qmmm_mpi%commqmmm,ier)
            end if
    # else
            call mpi_reduce(qmewald%mmpot,qmmm_scratch%matsize_red_scratch,qmmm_struct%nquant_nlink, &
                                MPI_DOUBLE_PRECISION,mpi_sum,0,qmmm_mpi%commqmmm,ier)
            if (qmmm_mpi%commqmmm_master) &
                qmewald%mmpot(1:qmmm_struct%nquant_nlink) = qmmm_scratch%matsize_red_scratch(1:qmmm_struct%nquant_nlink)
    # endif
        end if
    #endif

        !if we are keeping the QM image charges fixed (qm_ewald==2) we need to calculate the
        !potential at each QM atom due to the images here. If we are not keeping the charges
        !fixed (qm_ewald==1) we do this inside the scf routine at each scf step.
        !note on the very first step of MD scf_mchg will be zero here and we will also do
        !the calculation during the SCF and so use that result. For all other steps
        !scf_mchg at this point contains the charges from converged density matrix
        !calculated from the previous MD structure.
        if (qmmm_nml%qm_ewald==2) then
            ! The following calculation of Mulliken charges is needed only if NOT using
            ! DFTB. If we are using DFTB, the charges will already be calculated anyway, and
            ! will already be stored into scf_mchg.
            if (.not. qmmm_nml%qmtheory%DFTB) then
                !if we are doing QM_Ewald but are keeping the images fixed we don't calculate the Mulliken charges during
                !the SCF but keep them fixed at the previous step's values. Hence we need to calculate them here using
                !what should be the density matrix from the previous step.
                !All threads do this to save the time involved in reducing it.
                do i=1,qmmm_struct%nquant_nlink
                call qm2_calc_mulliken(i,scf_mchg(i))
                end do
            endif
            !Parallel
            call qm_ewald_qm_pot(qmmm_struct%nquant, qmmm_struct%nlink, scf_mchg, &
                qmmm_struct%qm_coords,qmewald%kvec)
    #ifdef MPI
            if (qmmm_nml%qmtheory%DFTB) then
            !At present only the master thread does DFTB calculations so if we are doing DFTB
            !Then we need to reduce the qmpot array from it's current distributed form. Hopefully
            !this can go away once the DFTB is properly parallelized.
    # ifdef USE_MPI_IN_PLACE
            if (qmmm_mpi%commqmmm_master) then
                call mpi_reduce(MPI_IN_PLACE,qmewald%qmpot,qmmm_struct%nquant_nlink, &
                                MPI_DOUBLE_PRECISION,mpi_sum,0,qmmm_mpi%commqmmm,ier)
            else
                call mpi_reduce(qmewald%qmpot,0,qmmm_struct%nquant_nlink, &
                                MPI_DOUBLE_PRECISION,mpi_sum,0,qmmm_mpi%commqmmm,ier)
            end if
    # else
            call mpi_reduce(qmewald%qmpot,qmmm_scratch%matsize_red_scratch,qmmm_struct%nquant_nlink, &
                                MPI_DOUBLE_PRECISION,mpi_sum,0,qmmm_mpi%commqmmm,ier)
            if (qmmm_mpi%commqmmm_master) &
                qmewald%qmpot(1:qmmm_struct%nquant_nlink) = qmmm_scratch%matsize_red_scratch(1:qmmm_struct%nquant_nlink)
    # endif
            end if
    #endif
        end if
        call timer_stop(TIME_QMMMEWALDENERGY)
    end if
    !==============================================
    !  END Ewald Potential Calculation (non-scf)
    !==============================================
    #endif  /* not SQM */

    end subroutine

    subroutine mlp_ewald_mm_pot(qm_xcrd, npairs, qm_coords, natom,rij_incore, rij_data,mmcharge,kvec)

    !Calculates the potential at the QM atom position due to the ewald sum of the MM atoms.
    !Called once per MD step

    !Written by Ross Walker (TSRI,2005)
    !Updated for QM_PME by Ross Walker Nov 2005. When doing the QM-MM interaction using PME
    !only the real space part is calculated here as the reciprocal space part should already
    !have been calculated and filled into mmpot.

    !Only REAL qm atoms see mm atoms.
    use constants, only : PI, INVSQRTPI, zero, one, two, AU_TO_EV
    use nblist, only : volume   
    use qmmm_module, only: qmmm_struct,qmewald, qmmm_mpi, qmmm_nml
    implicit none

    #include "qm2_array_locations.h"

    !Passed in
    integer, intent(in) :: npairs !Number of QM-MM pairs per QM atom. All QM atoms have the same list.
    integer, intent(in) :: natom !Total number of atoms in system MM+QM not including link atoms.
    _REAL_, intent(in) :: qm_coords(3,*) !Coordinates of the QM atoms
    _REAL_, intent(in) :: qm_xcrd(4,npairs)  !Wrapped qm coordinates, in same order as the pair list, laid out as
                                    ! x,y,z,charge,x,y,z,charge...
    _REAL_, intent(in) :: rij_data(QMMMNORIJ,*) !Null if not rij_incore
    _REAL_, intent(in) :: mmcharge(natom) !Amber's charge array but in electron units.
    _REAL_, intent(in) :: kvec(qmmm_mpi%totkq_count)
    logical, intent(in) :: rij_incore !Are RIJ values already stored?

    !Local
    _REAL_ :: erfcx, mmpottmp
    _REAL_ :: vec(3), r2, oneRIJ, RIJ
    _REAL_ :: x_cos, y_cos, z_cos, x_sin, y_sin, z_sin
    _REAL_ :: ktgs(8), ksum, mmchg, qmi(3), kvectmp
    _REAL_ :: kappa, total_mm_charge
    integer :: i, j, loop_count

    !For ew_coeff
    #include "ew_pme_recip.h"
    
    if (.NOT. qmmm_nml%qm_pme) then
        !======================================
        !  Calculate K Space Potential
        !======================================
        !This is done between QM and MM atoms. Compute the potential at the QM atom
        !position for the K-space Ewald summation.
        qmewald%mmpot(1:qmmm_struct%nquant_nlink) = 0.0d0 !Zeros entire array
        loop_count = 0
    !    do i = 1, totkq
        do i = qmmm_mpi%kvec_start, qmmm_mpi%kvec_end
        loop_count = loop_count + 1
        ktgs(1:8) = zero
        kvectmp = two*kvec(loop_count)
        do j = 1, natom
        !Do this over all MM atoms (skip QM)
    !       if (.not. qm_atom_mask(j)) then !Quicker just to loop through all atoms, mmchg will be zero for QM atoms
            !it is an MM atom
            x_cos =qmewald%ktable(1,j,loop_count)
            x_sin =qmewald%ktable(2,j,loop_count)
            y_cos =qmewald%ktable(3,j,loop_count)
            y_sin =qmewald%ktable(4,j,loop_count)
            z_cos =qmewald%ktable(5,j,loop_count)
            z_sin =qmewald%ktable(6,j,loop_count)
    
            mmchg = mmcharge(j)
            ktgs(1) = ktgs(1) + mmchg * x_cos*y_cos*z_cos
            ktgs(2) = ktgs(2) + mmchg * x_sin*y_sin*z_sin
            ktgs(3) = ktgs(3) + mmchg * x_cos*y_cos*z_sin
            ktgs(4) = ktgs(4) + mmchg * x_cos*y_sin*z_cos
            ktgs(5) = ktgs(5) + mmchg * x_cos*y_sin*z_sin
            ktgs(6) = ktgs(6) + mmchg * x_sin*y_sin*z_cos
            ktgs(7) = ktgs(7) + mmchg * x_sin*y_cos*z_sin
            ktgs(8) = ktgs(8) + mmchg * x_sin*y_cos*z_cos
    !       end if
        end do

        !Now loop over quantum atoms
        do j = 1, qmmm_struct%nquant_nlink
            ksum = zero
            x_cos =qmewald%qmktable(1,j, loop_count)
            x_sin =qmewald%qmktable(2,j, loop_count)
            y_cos =qmewald%qmktable(3,j, loop_count)
            y_sin =qmewald%qmktable(4,j, loop_count)
            z_cos =qmewald%qmktable(5,j, loop_count)
            z_sin =qmewald%qmktable(6,j, loop_count)
            ksum = ksum + x_cos*y_cos*z_cos*ktgs(1)
            ksum = ksum + x_sin*y_sin*z_sin*ktgs(2)
            ksum = ksum + x_cos*y_cos*z_sin*ktgs(3)
            ksum = ksum + x_cos*y_sin*z_cos*ktgs(4)
            ksum = ksum + x_cos*y_sin*z_sin*ktgs(5)
            ksum = ksum + x_sin*y_sin*z_cos*ktgs(6)
            ksum = ksum + x_sin*y_cos*z_sin*ktgs(7)
            ksum = ksum + x_sin*y_cos*z_cos*ktgs(8)
            qmewald%mmpot(j) = qmewald%mmpot(j) + ksum*kvectmp
        end do

        end do
        
        !======================================
        !  End Calculate K Space Potential
        !======================================
    end if !not qm_pme

    !==================================
    !  Calculate Real Space Potential
    !==================================
    !This is between QM and MM atoms, since the charge on the MM atoms does not change it
    !needs only be done once on each MD step before the SCF is done.

    !This is to correct for the overcounting in the reciprocal calculation.
    
    !TL:
    ! The usage of Ewald coefficient must be consistent:
    if (qmmm_nml%qm_pme) then
        kappa=ew_coeff  ! The Ewald coefficient from MM part should be used if MM PME contribution is used.
    else 
        kappa=qmewald%kappa  !  Otherwise the Ewald coefficient from QM part should be used.
    end if   
    
    
    ! TL:
    ! Calculate the direct Coulombic interactions between QM and MM atoms within qm_cut
    ! This information is useful to verify/compare Ewald calculations
    qmmm_struct%coulombic_eng=zero
    
    
    ! TL:
    ! The total MM charge is needed to calculate the "self" plasma term missed in the MM Ewald part
    total_mm_charge=zero
    do j = 1, natom  
        total_mm_charge=total_mm_charge+mmcharge(j)
    end do 
    total_mm_charge=-PI/(kappa*kappa)/volume*total_mm_charge
    
    if (rij_incore) then
        !Our QM-MM distances have already been calculated and stored
        loop_count = 0
    !    do i = 1, nquant_nlink
        do i = qmmm_mpi%nquant_nlink_start, qmmm_mpi%nquant_nlink_end
        mmpottmp = zero
        qmewald%coulpot(i)=zero
        do j = 1,npairs
            loop_count = loop_count+1
            call erfcfun(rij_data(QMMMRIJ,loop_count)*kappa,erfcx)
            mmpottmp = mmpottmp - qm_xcrd(4,j)*(one-erfcx)*rij_data(QMMMONERIJ,loop_count)
                                !qm_xcrd(4,j) = charge in electron units
            qmewald%coulpot(i)=qmewald%coulpot(i)+rij_data(QMMMONERIJ,loop_count)*qm_xcrd(4,j)
        end do !j=1,npairs
        qmewald%mmpot(i) = qmewald%mmpot(i)+mmpottmp + total_mm_charge
        
        end do !i=1, nquant
    else
        !We have to calculate the distance between QM-MM pairs on the fly
    !    do i = 1, nquant_nlink
        do i = qmmm_mpi%nquant_nlink_start, qmmm_mpi%nquant_nlink_end
        mmpottmp = zero
        qmewald%coulpot(i)=zero
        qmi(1:3) = qm_coords(1:3,i)
        do j = 1, npairs
            vec(1:3) = qmi(1:3) - qm_xcrd(1:3,j)
            r2 = vec(1)*vec(1) + vec(2)*vec(2) + vec(3)*vec(3)
            oneRIJ = one/sqrt(r2) 
            RIJ = r2*oneRIJ !one/oneRIJ
            call erfcfun(rij*kappa,erfcx)
            mmpottmp = mmpottmp - qm_xcrd(4,j)*(one-erfcx)*oneRIJ
            qmewald%coulpot(i)=qmewald%coulpot(i)+oneRIJ*qm_xcrd(4,j)
        end do !j=1,npairs
        qmewald%mmpot(i) = qmewald%mmpot(i)+mmpottmp + total_mm_charge
        end do !i = 1, nquant
    end if
    
    qmmm_struct%coulombic_eng=qmmm_struct%coulombic_eng*AU_to_EV
    !======================================
    !  End Calculate Real Space Potential
    !======================================
    return
    end subroutine qm_ewald_mm_pot

end subroutine