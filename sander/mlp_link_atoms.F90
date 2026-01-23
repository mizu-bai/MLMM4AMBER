! <compile=optimized>
#include "copyright.h"
#include "../include/assert.fh"
#include "../include/dprec.fh"

!Written by Ross Walker & Mike Crowley (TSRI, 2005)
module mlp_utils
  implicit none
contains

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

   subroutine identify_link_atoms_mlp(nbona, ib, jb)
      use ani_module, only : ani_nml, ani_struct
      implicit none
      ! Passed in
      integer, intent(in) :: nbona, ib(nbona), jb(nbona)
      ! Locals
      integer :: mm, i, j, kk, imm
      integer :: ier
      logical :: ii, jj


      kk = 0

      ! This subroutine identifies link atoms placed along bonds
      ! connecting quantum mechanical and molecular mechanical atoms.
      ! From this routine we obtain the number of link atoms and the pairs
      ! of atoms they are between.
      ani_struct%nlink = 0
      do i = 1, nbona    ! Loop over bonds without H and see if one atom is QM and one MM
         ii = .false.
         jj = .false.
         do j = 1, ani_struct%nquant
            ii = ii .or. ((ib(i)/3 + 1) == ani_struct%ani_mask_index(j))
            jj = jj .or. ((jb(i)/3 + 1) == ani_struct%ani_mask_index(j))
         end do
         if (ii .neqv. jj) then
            ani_struct%nlink = ani_struct%nlink + 1
         end if
      end do

      ! Now we know how many link atoms there are (stored in ani_struct%nlink)
      ier = 0
      if (ani_struct%nlink > 0) then
         allocate(ani_struct%link_pairs(2, ani_struct%nlink), stat = ier)
         REQUIRE(ier == 0)

         ! Redo loop to fill the link_pairs array with MM-QM bonds broken for link atoms
         mm = 1
         do i = 1, nbona
            ii = .false.
            jj = .false.
            do j = 1, ani_struct%nquant
               if ((ib(i)/3 + 1) == ani_struct%ani_mask_index(j)) then
                  kk = j
                  ii = .true.
               end if
               if ((jb(i)/3 + 1) == ani_struct%ani_mask_index(j)) then
                  kk = j
                  jj = .true.
               end if
            end do
            if (ii .neqv. jj) then  ! MM-QM boundary bond
               if (ii) then
                  ani_struct%link_pairs(1, mm) = (jb(i)/3 + 1)
               else
                  ani_struct%link_pairs(1, mm) = (ib(i)/3 + 1)
               end if
               ani_struct%link_pairs(2, mm) = kk
               mm = mm + 1
            end if
         end do

         ! EGB assumes the link_pairs list is sorted on the first index (the MM link pair id).
         call mlsort_link_pairs(ani_struct%link_pairs, ani_struct%nlink)
      end if

      ! Update the total number of QM atoms (including link atoms)
      ani_struct%nquant_nlink = ani_struct%nquant + ani_struct%nlink

      allocate(ani_struct%mm_link_mask(ani_nml%ani_natom), stat = ier)
      ani_struct%mm_link_mask = .false.

      ! Check that the link atoms satisfy the requirements:
      !   - Link atoms must be in numerical order.
      !   - MM link pairs must be unique.
      do i = 1, ani_struct%nlink - 1
         if (ani_struct%link_pairs(1, i) >= ani_struct%link_pairs(1, i + 1)) then
            write(6,*) 'MLMM: ERROR with link atom ', i
            write(6,*) 'MLMM: MM id is: ', ani_struct%link_pairs(1, i)
            if (i < ani_struct%nlink) then
               write(6,*) 'MLMM: id of next MM atom is: ', ani_struct%link_pairs(1, i + 1)
            end if
            call sander_bomb('identify_link_atoms', &
                           'Illegal Link Atom Specification.', &
                           'either a MM atom has been substituted by more than one link atom or the list of & MM link pairs is not in numerical order. Cannot continue.')
         end if
      end do

      if (ani_struct%nlink /= 0) then
         ! Reallocate ani_mask_index and ani_species arrays to make them nquant_nlink long
         call new_mlmm_struct_type(ani_struct)
         ! Now fill the link atoms atomic numbers
         do i = 1, ani_struct%nlink
            ani_struct%ani_species(ani_struct%nquant + i) = ani_nml%lnk_atomic_no
         end do
         ! Fill the link atom section of ani_mask_index with the mm link pair numbers,
         ! and set the mm_link_mask to true for mm link pair atoms.
         do i = 1, ani_struct%nlink
            imm = ani_struct%link_pairs(1, i)
            ani_struct%ani_mask_index(ani_struct%nquant + i) = imm
            ani_struct%mm_link_mask(imm) = .true.
         end do
      else
         write(6,*) "No Boundary Detected"
      end if
      
      ! Simple Allocation
      if (ani_struct%nlink>0) then
         if ( .not. associated ( ani_struct%mlp_resp_charges ) ) then
            allocate ( ani_struct%mlp_resp_charges(ani_struct%nquant+ani_struct%nlink), stat=ier )
            REQUIRE(ier == 0)
         end if
      else 
         if ( .not. associated ( ani_struct%mlp_resp_charges ) ) then
            allocate ( ani_struct%mlp_resp_charges(ani_struct%nquant), stat=ier )
            REQUIRE(ier == 0)
         end if
      end if

   end subroutine identify_link_atoms_mlp

   subroutine adj_mm_link_pair_crd_mlp(unimaged_coords)

   !This routine will save the coordinates of mm link pair atoms from the main amber 
   !coordinate array (unimaged) and then replace the coordinates of these atoms with
   !the corresponding link atom coordinate - this is used for things like qm_ewald ktable 
   !and GB.

   !If lnk_dis < 0.0d0 then the link atom is placed on top of the MM link pair atom which effectively
   !means there is no change.

   use ani_module, only : ani_struct, ani_nml
   implicit none

   !passed in
   _REAL_, intent(inout) :: unimaged_coords(3,*) !natom long - amber's unimaged coordinate array (x)

   !Local
   integer :: ier=0
   integer :: i, im, iq
   _REAL_ :: qmx, qmy, qmz, xij, yij, zij, rij2, onerij

      if (ani_nml%lnk_dis < 0.0d0) return !link atom sits on top of MMlink pair atom.

   !Allocate mm_link_pair_saved_coords if first call
      if (ani_struct%adj_mm_link_pair_crd_first_call) then
      ani_struct%adj_mm_link_pair_crd_first_call = .false.
      ani_struct%mmcoords_contains_lnk_coords = .false.
      if (ani_struct%nlink > 0) then
         allocate(ani_struct%mm_link_pair_saved_coords(3,ani_struct%nlink), stat=ier)
         REQUIRE(ier == 0)
      end if
      end if

      if (ani_struct%mmcoords_contains_lnk_coords) then
      call sander_bomb('adj_mm_link_pair_crd','Call to set the mm link pair atom coordinates to be link atom coords', &
                        'when the main amber coordinate array already contains the link atom coordinates.')
      end if

      !link atom sees MM region then we need to save the coordinates of the MM link
      !pairs from amber's MAIN coordinate array (unimaged) and then work out what the link atom
      !coordinates should be in this reference frame and then insert them in.

      do i = 1, ani_struct%nlink
      !Save the MM atom's coordinates first
      im = ani_struct%link_pairs(1,i) !Position of mm atom in main amber coords array
      ani_struct%mm_link_pair_saved_coords(1:3,i) = unimaged_coords(1:3,im)

      iq = ani_struct%ani_mask_index(ani_struct%link_pairs(2,i)) !Position of qm atom in main amber coords array
      qmx = unimaged_coords(1,iq)
      qmy = unimaged_coords(2,iq)
      qmz = unimaged_coords(3,iq)
      xij = unimaged_coords(1,im) - qmx
      yij = unimaged_coords(2,im) - qmy
      zij = unimaged_coords(3,im) - qmz
      rij2 = xij*xij + yij*yij + zij*zij
      onerij = 1.0d0/sqrt(rij2) * ani_nml%lnk_dis
      unimaged_coords(1,im) = xij * onerij + qmx
      unimaged_coords(2,im) = yij * onerij + qmy
      unimaged_coords(3,im) = zij * onerij + qmz
      end do

      ani_struct%mmcoords_contains_lnk_coords = .true.

      return

   end subroutine adj_mm_link_pair_crd_mlp

   subroutine rst_mm_link_pair_crd_mlp(unimaged_coords)

   !This routine replaces the mm coordinates from the mm_link_pair_saved array back
   !into the main amber array.

   use ani_module, only : ani_struct, ani_nml
   implicit none

   !Passed in
   _REAL_, intent(out) :: unimaged_coords(3,*) !natom long - amber's unimaged coord array

   !Local
   integer :: i, im

   !Note if lnk_dis < 0.0d0 then the link atom sits on top of the MMlink atom so there is nothing to do.
   if (ani_nml%lnk_dis < 0.0d0) return !link atom sits on top of MMlink pair atom.

   if (.not. ani_struct%mmcoords_contains_lnk_coords) then
      call sander_bomb('rst_mm_link_pair_crd','Call to restore the mm link pair atom coordinates with the mm coords', &
                        'when the main amber coordinate array does not contain link atom coordinates.')
   end if

   do i = 1, ani_struct%nlink
      im = ani_struct%link_pairs(1,i) !Position of mm atom in main amber coords array
      unimaged_coords(1:3,im) = ani_struct%mm_link_pair_saved_coords(1:3,i)

   end do

   ani_struct%mmcoords_contains_lnk_coords = .false.

   return

   end subroutine rst_mm_link_pair_crd_mlp


   !+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
   ! Sorts the array of link atom pairs into numerical order
   subroutine mlsort_link_pairs(link_pairs, nlink)
      implicit none
      integer, intent(in) :: nlink
      integer, intent(inout) :: link_pairs(2, nlink)
      ! Local variables
      integer :: i, j, lcurrent, qmcurrent

      ! Sort array in ascending order based on the first index
      do i = 1, nlink
         lcurrent = link_pairs(1, i)
         qmcurrent = link_pairs(2, i)
         do j = i + 1, nlink
            if (lcurrent > link_pairs(1, j)) then
               link_pairs(1, i) = link_pairs(1, j)
               link_pairs(2, i) = link_pairs(2, j)
               link_pairs(1, j) = lcurrent
               link_pairs(2, j) = qmcurrent
               lcurrent = link_pairs(1, i)
               qmcurrent = link_pairs(2, i)
            end if
         end do
      end do
   end subroutine mlsort_link_pairs
   !+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

   subroutine extend_integer_array_mlp(iarr, new_size)
      implicit none
      integer, pointer :: iarr(:)
      integer, intent(in) :: new_size
      integer :: ier, old_size
      integer, allocatable :: tmp(:)

      old_size = size(iarr)
      if (old_size < new_size) then
         allocate(tmp(old_size), stat = ier)
         if (ier /= 0) stop "Allocation error in tmp"
         tmp(:) = iarr(:)

         deallocate(iarr, stat = ier)
         if (ier /= 0) stop "Deallocation error in iarr"

         allocate(iarr(new_size), stat = ier)
         if (ier /= 0) stop "Allocation error in iarr"

         iarr(1:old_size) = tmp(1:old_size)
         iarr(old_size+1:new_size) = 0

         deallocate(tmp, stat = ier)
         if (ier /= 0) stop "Deallocation error in tmp"
      end if
   end subroutine extend_integer_array_mlp

   subroutine extend_real_array_mlp(rarr, new_size)
   implicit none
   real, pointer :: rarr(:)
   integer, intent(in) :: new_size
   integer :: old_size, ier
   real, allocatable :: tmp(:)

   old_size = size(rarr)
   if (old_size < new_size) then
      allocate(tmp(old_size), stat = ier)
      if (ier /= 0) stop "Allocation error in tmp"
      tmp(:) = rarr(:)

      deallocate(rarr, stat = ier)
      if (ier /= 0) stop "Deallocation error in rarr"

      allocate(rarr(new_size), stat = ier)
      if (ier /= 0) stop "Allocation error in rarr"

      rarr(1:old_size) = tmp(1:old_size)
      rarr(old_size+1:new_size) = 0.0

      deallocate(tmp, stat = ier)
      if (ier /= 0) stop "Deallocation error in tmp"
   end if
   end subroutine extend_real_array_mlp

   subroutine extend_double_array_mlp(rarr, new_size)
   implicit none
   double precision, pointer :: rarr(:)
   integer, intent(in) :: new_size
   integer :: old_size, ier
   double precision, allocatable :: tmp(:)

   old_size = size(rarr)
   if (old_size < new_size) then
      allocate(tmp(old_size), stat = ier)
      if (ier /= 0) stop "Allocation error in tmp"
      tmp(:) = rarr(:)

      deallocate(rarr, stat = ier)
      if (ier /= 0) stop "Deallocation error in rarr"

      allocate(rarr(new_size), stat = ier)
      if (ier /= 0) stop "Allocation error in rarr"

      rarr(1:old_size) = tmp(1:old_size)
      rarr(old_size+1:new_size) = 0.0

      deallocate(tmp, stat = ier)
      if (ier /= 0) stop "Deallocation error in tmp"
   end if
   end subroutine extend_double_array_mlp

   subroutine new_mlmm_struct_type(self)
      use ani_module, only : ani_struct_type,ani_nml, ani_struct
      implicit none
      type(ani_struct_type), intent(inout) :: self
      integer :: natom, nquant, nlink, ier
      integer :: i

      natom  = self%natom
      nquant = self%nquant
      nlink  = self%nlink

      if (.not. associated(self%ani_mask_index)) then
         allocate(self%ani_mask_index(nquant+nlink), stat = ier)
         if (ier /= 0) then
            print *, "Allocation error for ani_mask_index"
            stop
         end if
      else
         call extend_integer_array_mlp(self%ani_mask_index, nquant+nlink)
      end if

      if (.not. associated(self%ani_coordinates)) then
         allocate(self%ani_coordinates(3*(nquant+nlink)), stat = ier)
         if (ier /= 0) then
            print *, "Allocation error for ani_coordinates"
            stop
         end if
      else
         call extend_real_array_mlp(self%ani_coordinates, 3*(nquant+nlink))
      end if

      if (.not. associated(self%ani_gradient)) then
         allocate(self%ani_gradient(3*(nquant+nlink)), stat = ier)
         if (ier /= 0) then
            print *, "Allocation error for ani_gradients"
            stop
         end if
      else
         call extend_double_array_mlp(self%ani_gradient, 3*(nquant+nlink))
      end if


      if (.not. associated(self%ani_species)) then
         allocate(self%ani_species(nquant+nlink), stat = ier)
         if (ier /= 0) then
            print *, "Allocation error for ani_species"
            stop
         end if
      else
         call extend_integer_array_mlp(self%ani_species, nquant+nlink)
      end if

      if (.not. associated(self%mm_link_mask)) then
         allocate(self%mm_link_mask(natom), stat = ier)
         if (ier /= 0) then
            print *, "Allocation error for mm_link_mask"
            stop
         end if
      end if

      if (.not. self%adj_mm_link_pair_crd_first_call) then
          if ( associated ( self%mm_link_pair_saved_coords ) ) then
             deallocate ( self%mm_link_pair_saved_coords, stat = ier )
             REQUIRE(ier == 0)
          end if
       end if

      ! Define the link atom type
      do i = 1, self%nlink
         self%ani_species(self%nquant+i)= ani_nml%lnk_atomic_no
      end do

   end subroutine new_mlmm_struct_type


   subroutine position_link_atoms_mlp(unimaged_coords)
   ! This routine positions link atoms a distance of lnk_dis along the bond vector
   ! connecting the two atoms.
   !
   ! If lnk_dis < 0.0d0 then the link atom is placed on top of the MM link pair atom.
   !
   ! At this point ani_coordinates from the ani_struct should contain the real QM atom
   ! coordinates. We will place the link atom coordinates at the end of this array.
   ! Hence it must have been allocated as 3*nquant+nlink long.
   use ani_module, only : ani_nml, ani_struct
   implicit none

   ! Passed in: unimaged_coords is now a 1D array containing Amber coordinates.
   ! Its length should be 3*natom.
   _REAL_, intent(in) :: unimaged_coords(*)

   ! Local variables
   _REAL_ :: xij, yij, zij, rij2, onerij, qmx, qmy, qmz
   integer :: i, offset, im, iq, it

   ! offset points to the last real QM atom.
   offset = ani_struct%nquant

   if (ani_nml%lnk_dis < 0.0d0) then
      ! The link atom will simply be given the coordinates of the MM_link_pair atom.
      do i = 1, ani_struct%nlink
         ! Get atom identities
         im = ani_struct%link_pairs(1,i)      ! MM atom index in main Amber coords array
         it = ani_struct%link_pairs(2,i)
         iq = ani_struct%ani_mask_index(it)
         qmx = unimaged_coords((iq-1)*3 + 1)
         qmy = unimaged_coords((iq-1)*3 + 2)
         qmz = unimaged_coords((iq-1)*3 + 3)
         xij = unimaged_coords((im-1)*3 + 1) - qmx
         yij = unimaged_coords((im-1)*3 + 2) - qmy
         zij = unimaged_coords((im-1)*3 + 3) - qmz
         offset = offset + 1
         ani_struct%ani_coordinates((offset-1)*3 + 1) = xij + ani_struct%ani_coordinates((it-1)*3 + 1)
         ani_struct%ani_coordinates((offset-1)*3 + 2) = yij + ani_struct%ani_coordinates((it-1)*3 + 2)
         ani_struct%ani_coordinates((offset-1)*3 + 3) = zij + ani_struct%ani_coordinates((it-1)*3 + 3)
      end do
   else
      ! The link atom will get placed at lnk_dis along the bond vector.
      do i = 1, ani_struct%nlink
         ! Get atom identities
         im = ani_struct%link_pairs(1,i)      ! MM atom index in main Amber coords array
         it = ani_struct%link_pairs(2,i)
         iq = ani_struct%ani_mask_index(it)
         qmx = unimaged_coords((iq-1)*3 + 1)
         qmy = unimaged_coords((iq-1)*3 + 2)
         qmz = unimaged_coords((iq-1)*3 + 3)
         xij = unimaged_coords((im-1)*3 + 1) - qmx
         yij = unimaged_coords((im-1)*3 + 2) - qmy
         zij = unimaged_coords((im-1)*3 + 3) - qmz
         rij2 = xij*xij + yij*yij + zij*zij
         onerij = 1.0d0/sqrt(rij2) * ani_nml%lnk_dis
         offset = offset + 1
         ani_struct%ani_coordinates((offset-1)*3 + 1) = xij * onerij + ani_struct%ani_coordinates((it-1)*3 + 1)
         ani_struct%ani_coordinates((offset-1)*3 + 2) = yij * onerij + ani_struct%ani_coordinates((it-1)*3 + 2)
         ani_struct%ani_coordinates((offset-1)*3 + 3) = zij * onerij + ani_struct%ani_coordinates((it-1)*3 + 3)
      end do

   end if
      !write(6,*) qmx,qmy,qmz
      !write(6,*) unimaged_coords((im-1)*3 + 1),unimaged_coords((im-1)*3 + 2),unimaged_coords((im-1)*3 + 3)
      !write

   return
   end subroutine position_link_atoms_mlp


   subroutine print_link_atom_info_mlp( mlcoords, atom_type )

      !Writes out link atom info to mdout file

      use ani_module, only : ani_struct
      use constants, only : INV_AMBER_ELECTROSTATIC
      implicit none

      !Passed in
      real mlcoords(3,ani_struct%nquant_nlink)
      character(len=4), intent(in):: atom_type(*)

      integer i,j

      write(6,'(/"MLMM: Link Atom Information")')
      write(6,'("MLMM: ------------------------------------------------------------------------")')
      !ONLY PRINT XYZ COORDS IF THERE ARE LINK ATOMS
      if (ani_struct%nlink>0) then
         write(6,'("MLMM:  nlink = ",i5,"                   Link Coords              Resp Charges")') ani_struct%nlink
         write(6,'("MLMM:    MM(typ)  -  ML(typ)      X         Y         Z         MM        ML")')
         !Charges of MM link pairs has been zeroed in main array so we have to use the saved charges
         do j = 1, ani_struct%nlink
            write(6,'("MLMM:",i6," ",A4," ",i6," ",A4,3F10.3)') &
               ani_struct%link_pairs(1,j), atom_type(ani_struct%link_pairs(1,j)), &
               ani_struct%ani_mask_index(ani_struct%link_pairs(2,j)), &
               atom_type(ani_struct%ani_mask_index(ani_struct%link_pairs(2,j))), &
               ( mlcoords(i,j+ani_struct%nquant), i=1,3 )
         end do
      else
         write(6,'("MLMM: nlink = ",i5)') ani_struct%nlink
      end if
      write(6,'("MLMM: ------------------------------------------------------------------------")')

      return

   end subroutine print_link_atom_info_mlp

   subroutine distribute_lnk_f_mlp(forcemod,flink,mmcoord,unimaged_qmcoord,link_distance)
   !Written by Ross Walker (TSRI, 2005)
   !This subroutine uses the chain rule to distribute the force
   !that was on the link atom flink(x,y,z) between the MM and QM
   !pair that the link atom sat between.

   !The re-calculated force is returned in forcemod. The new QM atom force
   !should then be:

   !FQM(x,y,z)=FQM(x,y,z)+Flink(x,y,z)-FORCEMOD

   !On the MM atom it should be:

   !FMM(x,y,z)=FMM(x,y,z)+FORCEMOD

   !Note in the case of lnk_dis < 0.0d0 then the link atom distance
   !is no longer constant and so the differential is wrong since
   !d(L-QM) is no longer a constant. However, the constraint is
   !that it always has to sit on top of the MM atom thus the
   !force modification is simply that the force on the link
   !atom should just be placed entirely on the MMlink pair atom.

      implicit none

   !Passed in
      _REAL_, intent(out) :: forcemod(3)
      _REAL_, intent(in) :: flink(3) !Force on link atom as calculated in QM calc
      _REAL_, intent(in) :: mmcoord(3) !Coordinates of MM atom in link pair (Unimaged from x array)
      _REAL_, intent(in) :: unimaged_qmcoord(3) !Unimaged coordinate of qm atom (from x array)
      _REAL_, intent(in) :: link_distance !The link atom distance from the QM atom as it was placed 
                                          !along the QM-MM bond vector (in angstroms).

   !Local
      _REAL_ :: R2, oneR, dotprod, vec(3)
      _REAL_ :: lnk_dis_oneR

   !If the link_distance is < 0.0d0 then the link atom was placed on top of the MM link pair atom.
      if (link_distance < 0.0d0) then
         forcemod(1:3) = flink(1:3)
      else
         vec(1:3) = mmcoord(1:3) - unimaged_qmcoord(1:3)

         R2 = vec(1)*vec(1)+vec(2)*vec(2)+vec(3)*vec(3)

         oneR = 1.0d0 / sqrt(R2)
   
         lnk_dis_oneR = link_distance*oneR

         vec(1:3) = vec(1:3)*oneR

         dotprod = flink(1)*vec(1)+flink(2)*vec(2)+flink(3)*vec(3)

         forcemod(1) = lnk_dis_oneR*(flink(1)-(dotprod*vec(1))) 
         forcemod(2) = lnk_dis_oneR*(flink(2)-(dotprod*vec(2))) 
         forcemod(3) = lnk_dis_oneR*(flink(3)-(dotprod*vec(3))) 
      end if
         !write(6,*) forcemod(1), forcemod(2), forcemod(3)
         !write(6,*) mmcoord(1), mmcoord(2), mmcoord(3)
         !write(6,*) unimaged_qmcoord(1), unimaged_qmcoord(2), unimaged_qmcoord(3)

      return
   end subroutine distribute_lnk_f_mlp

   subroutine distribute_link_atom_force_mlp(coords, natom, f)
      use ani_module, only : ani_nml, ani_struct
      implicit none

      ! Passed in:
      !   coords: 1D Amber coordinate array; its length should be natom*3.
      !   f: 1D force array; same length as coords.
      _REAL_, intent(in) :: coords(natom*3)
      _REAL_, intent(inout)   :: f(natom*3)
      integer, intent(in)   :: natom

      integer :: i, lnk_no, mm_no, qm_no, grad_index
      _REAL_ :: forcemod(3)

      do i = 1, ani_struct%nlink

            ! Calculate the starting index for the MM atom's coordinates in the 1D array.
            ! For an MM atom number stored in ani_struct%link_pairs(1,i), its x coordinate index is:
            !    index = 3 * (atom_number - 1) + 1
            ! Thus:
            mm_no = 3 * ani_struct%link_pairs(1, i) - 2

            ! Get the link atom index corresponding to the QM atom for this link pair.
            lnk_no = ani_struct%link_pairs(2, i)
            qm_no = 3 * ani_struct%ani_mask_index(lnk_no) - 2

            ! Compute the starting index for the gradient of the link atom in ani_gradient.
            ! The link atoms are appended after the original QM atoms, so the gradient for the
            ! (nquant+i)-th atom starts at:
            grad_index = (ani_struct%nquant + i - 1) * 3 + 1

            ! Call distribute_lnk_f using a slice of ani_gradient (length 3) corresponding to the link atom.
            call distribute_lnk_f_mlp(forcemod, &
               ani_struct%ani_gradient(grad_index : grad_index + 2), &
               coords(mm_no), coords(qm_no), ani_nml%lnk_dis)
            !write(6,*) ani_nml%lnk_dis
            ! Update the MM atom force: subtract forcemod from the MM atom's force components.
            f(mm_no)   = f(mm_no)   + forcemod(1)
            f(mm_no+1) = f(mm_no+1) + forcemod(2)
            f(mm_no+2) = f(mm_no+2) + forcemod(3)

            ! Update the QM atom force:
            ! Subtract the corresponding gradient value and then add forcemod.
            f(qm_no)   = f(qm_no)   + ani_struct%ani_gradient(grad_index)   - forcemod(1)
            f(qm_no+1) = f(qm_no+1) + ani_struct%ani_gradient(grad_index+1) - forcemod(2)
            f(qm_no+2) = f(qm_no+2) + ani_struct%ani_gradient(grad_index+2) - forcemod(3)
            !write(6,*) "Link force"
            !write(6,*) ani_struct%ani_gradient(grad_index), ani_struct%ani_gradient(grad_index+1),ani_struct%ani_gradient(grad_index+2)
            !write(6,*) "force modify"
            !write(6,*)  forcemod(1),forcemod(2),forcemod(3)
      end do

      return
   end subroutine distribute_link_atom_force_mlp

   


end module mlp_utils
