! <compile=optimized>
#include "copyright.h"
#include "../include/dprec.fh"
#include "../include/assert.fh"
!QMMM Charge adjustment routines: Written by Ross Walker (TSRI 2005)

!Save charge array of ML region atom
subroutine mlp_save_charge(charge)

    !Zero's the Q charges in array charges - before it does this though
    !it copies the current QM atom charges to the array qmmm_struct%qm_resp_charges

    use ani_module, only : ani_nml,ani_struct
    use constants, only : zero
    implicit none

    !Passed in
    _REAL_ charge(*)

    !local
    integer i, iatom

    allocate(ani_struct%mlp_resp_charges(ani_struct%nquant_nlink))


    ani_struct%mlp_resp_charge_sum = zero
    
    do i=1,ani_struct%nquant_nlink    !loop over all quantum atoms also with link atom
      iatom = ani_struct%ani_mask_index(i)
      ani_struct%mlp_resp_charges(i) = charge(iatom)
      ani_struct%mlp_resp_charge_sum = ani_struct%mlp_resp_charge_sum + &
                                      charge(iatom)
      charge(iatom) = zero ! Zero for PME calculation
    end do

    return

end subroutine mlp_save_charge



!Zeros out charges on QM atoms
subroutine mlp_zero_charges(charge,save_charges)

    !Zero's the Q charges in array charges - before it does this though
    !it copies the current QM atom charges to the array qmmm_struct%qm_resp_charges

    use ani_module, only : ani_nml,ani_struct
    use constants, only : zero
    implicit none

    !Passed in
    _REAL_ charge(*)
    logical, intent(in) :: save_charges

    !local
    integer i, iatom

    if (save_charges) then
        ani_struct%mlp_resp_charge_sum = zero
        
        do i=1,ani_struct%nquant    !loop over all quantum atoms
        iatom = ani_struct%ani_mask_index(i)
        ani_struct%mlp_resp_charges(i) = charge(iatom)
        ani_struct%mlp_resp_charge_sum = ani_struct%mlp_resp_charge_sum + &
                                        charge(iatom)
        charge(iatom) = zero
        end do
    else
        do i=1,ani_struct%nquant    !loop over all quantum atoms
        iatom = ani_struct%ani_mask_index(i)
        charge(iatom) = zero
        end do
    end if

    return

end subroutine mlp_zero_charges

subroutine mlp_zero_mm_link_pair_main_chg(nlink,link_pairs,charges,save_charges)
!This subroutine is used to zero the charge on any MM atom that is part
!of a QM-MM link pair. The charge is zeroed in the main charge array and the
!scaled mm charge array. This has the
!effect of removing the interaction between the MM link pair atom and all the Real
!QM atoms AND MM-MMlinkpair interactions.

  use ani_module, only : ani_nml, ani_struct 
  implicit none

!Passed in
  integer, intent(in) :: nlink
  integer, intent(in) :: link_pairs(2,nlink)
  _REAL_, intent(inout) :: charges(*)
  logical, intent(in) :: save_charges

!Local
  integer i,y,ier

  if (save_charges) then
    do i = 1, nlink
      y = link_pairs(1,i) !The  id of the MM link pair atom
      ani_struct%mlp_resp_charges(ani_struct%nquant + i)=charges(y)
      charges(y) = 0.0d0 !Zero the charge on this MM atom.
    end do
  else
    do i = 1, nlink
      y = link_pairs(1,i) !The  id of the MM link pair atom
      charges(y) = 0.0d0 !Zero the charge on this MM atom.
    end do
  end if

  return

end subroutine mlp_zero_mm_link_pair_main_chg

subroutine mlp_adjust_q(adjust_q, natom, nquant, nquant_nlink, nlink, charge, iqmatoms, &
                         qmcharge, atom_mask, mm_link_mask, master, coords)
    !
    !This routine must be called BEFORE zeroing the QM and MML charges.
    ! Note: This subroutine should never be called for mechanical embedding (qmmm_int=5)
    !
    !This subroutine is responsible for adjusting the resp charge of certain MM atoms in order
    !to ensure that the total system charge is conserved. This is particularly important in QMMM
    !GB simulations.
    !
    !When a QM region is selected RESP charges that are the sum of all QM + all MM link pair atoms
    !are deleted from the system and replaced with the value of QM charge. Thus the missing charge
    !is the difference between these values. E.g. if QM+MM link summed to +0.35 electrons and the
    !QM charge was zero then +0.35 would need to be added to the remaining MM region somehow.

    use constants, only : zero, INV_AMBER_ELECTROSTATIC, AMBER_ELECTROSTATIC
    use ani_module, only: ani_struct  ! lam81
    implicit none

    !Passed in
    integer, intent(in) :: adjust_q,natom, nquant, nquant_nlink, nlink
    integer, intent(in) :: iqmatoms(nquant_nlink)
    integer, intent(in) :: qmcharge
    _REAL_, intent(inout) :: charge(natom), coords(3,natom)
    logical, intent(in) :: atom_mask(natom), mm_link_mask(natom)
    logical, intent(in) :: master

    !Local
    integer :: i,j, closest_id, link_no
    _REAL_ :: q_correction_sum, q_correction, correction, final_q_sum
    _REAL_ :: smallest_dist, vec(3), link_coord(3), r2

    !If this is a pure QM calculation then there is nothing to do here.
    if (nquant == natom) return

    !q_correction = Sum(QM+MML) - QM_Charge

    q_correction_sum = zero

    !iqmatoms contains the MM number of the QM atom or the MML number of the link atom.
    do i = 1, nquant_nlink
        q_correction_sum = q_correction_sum + charge(iqmatoms(i))
    end do
    q_correction = q_correction_sum - dble(qmcharge)*AMBER_ELECTROSTATIC

    if (adjust_q == 2) then
        !if adjust_q == 2 then we simply divide the correction sum by the number of remaining
        !atoms and then add that value to each atom.
        !Sanity check - need natom-nquant_nlink >= 1
        if ((natom - nquant_nlink)<1) &
            call sander_bomb('qmmm_adjust_q','QMMM: Error adjust_q=2 requires natom-(nquant+nlink)>=1','abort')

        correction = q_correction / dble(natom-nquant_nlink) !Should never divide by zero here as code
                                                            !returns above if nquant==natom. - i.e. pure QM run.

        final_q_sum = qmcharge * AMBER_ELECTROSTATIC
        do i = 1, natom
        !Go through each atom adding correction to it's charge if it
        !is not a QM or MM Link atom.
        if ((.not. atom_mask(i)) .and. (.not. mm_link_mask(i))) then
            charge(i) = charge(i) + correction
            final_q_sum = final_q_sum+charge(i)
        end if
        end do

        if (master) then ! lam81
        write(6,'("MLMM: ADJUSTING CHARGES")')
        write(6,'("MLMM: ----------------------------------------------------------------------")')
        write(6,'("MLMM: Uniformly adjusting the charge of MM atoms to conserve total charge.")')
        write(6,'("MLMM:                             qm_charge = ",i4)') qmcharge
        write(6,'("MLMM: QM atom RESP charge sum (inc MM link) = ",f8.3)' ) q_correction_sum*INV_AMBER_ELECTROSTATIC
        write(6,'("MLMM: Adjusting each MM atom resp charge by = ",f8.3)') correction*INV_AMBER_ELECTROSTATIC
        write(6,'("MLMM:          Sum of MM + QM region is now = ",f8.3)') final_q_sum*INV_AMBER_ELECTROSTATIC
        write(6,'("MLMM: ----------------------------------------------------------------------")')
        end if

    end if


    return

end subroutine mlp_adjust_q