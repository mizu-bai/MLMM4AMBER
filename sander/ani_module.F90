module ani_module
    use findmask
    ! Removed: use lmod_driver (not actually used, and causes circular dependency)
    use iso_c_binding

    implicit none
    private
    public :: ani_nml, ani_struct, init_isani, init_ani_coord_species, ani_struct_type, mlp_scratch

    integer, dimension(:), pointer :: isani
    integer :: ani_error

    type ani_nml_type
        logical :: ifmlp
        integer :: anitype
        character(len=256) :: animask
        integer :: ani_natom
        character(len=32) :: mlp_model   ! Model name (e.g., 'ani2x', 'mace_s', 'aimnet2')
        integer :: gpu_id
        integer :: mlp_shake
        integer :: mlp_confine
        real :: confine1, confine2, confinek
        real :: lnk_atomic_no=1
        double precision :: lnk_dis=1.09d0  !Methyl C-H distance
        integer :: lnk_method=1
        real :: mlp_charge=0.0            ! System charge (default 0 = neutral)
        integer :: mlp_multi=1            ! Multiplicity 2S+1 (default 1 = singlet)
    end type ani_nml_type

    type ani_struct_type
        real(c_float), pointer, dimension(:) :: ani_coordinates
        integer, pointer, dimension(:) :: ani_species
        double precision, pointer, dimension(:) :: ani_gradient
        real, allocatable, dimension(:) :: ani_mass
        real, allocatable :: ani_link_atom(:)
        real :: ani_reference_energy
        real :: ani_energy
        integer, dimension(:), pointer :: ani_isani
        integer :: natom
        integer :: ifmlp = 0

        ! ani_mask_index plays same role as qmmm_struct%iqmatoms
        integer, pointer, dimension(:) :: ani_mask_index
        real :: ani_virial(4)
        real :: ani_mom_p(3)
        real :: ani_ekrot, ani_ekcm
        real :: ani_mass_center(3)
        integer:: nlink

        ! nquant is to be compatible with qmmm_struct%nquant
        integer :: nquant
        integer :: nquant_nlink
        
        integer, dimension(:,:), pointer :: link_pairs => null()
        logical, dimension(:), pointer :: mm_link_mask => null()
        
        logical :: adj_mm_link_pair_crd_first_call = .true.
        logical :: mmcoords_contains_lnk_coords = .false.
        double precision, dimension(:,:), pointer :: mm_link_pair_saved_coords => null()

        ! PME
        double precision :: mm_recip_e = 0.0d0
        double precision, dimension(:), pointer :: mlp_resp_charges => null()
        double precision :: mlp_resp_charge_sum

    end type ani_struct_type

    type mlp_scratch_type
        ! PME
        double precision, dimension(:), pointer :: mlp_real_scratch !Real scratch array - 4*natom.
        double precision, dimension(:), pointer :: mlp_pme_scratch

    end type mlp_scratch_type

    type(ani_nml_type), save :: ani_nml
    type(ani_struct_type), save :: ani_struct
    type(mlp_scratch_type), save :: mlp_scratch

contains

    subroutine init_isani(natom)
        integer, intent(in) :: natom
        
        allocate(isani( natom ), stat=ani_error)
        if (ani_error /= 0) then
            print *, "Error in allocation"
            stop
        endif
        ani_struct%ani_isani => isani

    end subroutine init_isani

    subroutine init_ani_coord_species(ani_atom)
        integer, intent(in) :: ani_atom
        allocate(ani_struct%ani_coordinates(ani_atom*3), stat=ani_error)
        allocate(ani_struct%ani_species(ani_atom), stat=ani_error)
        allocate(ani_struct%ani_gradient(ani_atom*3), stat=ani_error)  
        allocate(ani_struct%ani_mask_index(ani_atom), stat=ani_error)
        allocate(ani_struct%ani_mass(ani_atom), stat=ani_error)
        if (ani_error /= 0) then
            print *, "Error in allocation"
            stop
        endif
    end subroutine init_ani_coord_species

    
end module ani_module

module ml_shared
  double precision, dimension(:), allocatable :: ml_force
  integer, dimension(:), allocatable :: ani_mask_index
end module ml_shared