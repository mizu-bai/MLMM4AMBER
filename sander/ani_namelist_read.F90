module mlp_namelist_read
    use ani_module, only: ani_nml
    implicit none

    contains

    subroutine read_mlp_namelist(read_file)
        logical, intent(in) :: read_file
        integer :: ifind, unit_number
        character(len=128) :: filename
        logical :: mdin_mlp
        integer :: anitype, ani_natom, mlp_shake, gpu_id
        character(len=32) :: mlp_model   ! Model name string
        character(len=8192) :: animask
        integer :: mlp_confine
        real :: confine1, confine2, confinek
        integer :: lnk_atomic_no, lnk_method
        double precision :: lnk_dis
        real :: mlp_charge                ! System charge
        integer :: mlp_multi              ! Multiplicity (2S+1)

        ! Define namelist
        namelist /mlp/ animask, anitype, ani_natom, mlp_model, mlp_shake, mlp_confine, &
                       confine1, confine2, confinek, lnk_atomic_no, lnk_dis, lnk_method, &
                       gpu_id, mlp_charge, mlp_multi

        ! Set default values
        mlp_shake = 0
        anitype = 0
        animask = ''
        ani_natom = 0
        mlp_model = 'ani2x'   ! Default model
        gpu_id = 0
        mlp_confine = 0
        confine1 = 0.0
        confine2 = 1.0
        confinek = 0.0
        lnk_atomic_no = 1     ! Hydrogen
        lnk_method = 1
        lnk_dis = 1.09d0
        mlp_charge = 0.0      ! Neutral system
        mlp_multi = 1         ! Singlet
        ani_nml%anitype = anitype
        ani_nml%animask = animask
        ani_nml%ani_natom = ani_natom
        ani_nml%mlp_model = 'ani2x'   ! Default model
        ani_nml%gpu_id = 0            ! Default GPU 0
        ani_nml%mlp_shake = mlp_shake
        ani_nml%mlp_confine = 0
        ani_nml%confine1 = 0.0
        ani_nml%confine2 = ani_nml%confine1 + 1.0
        ani_nml%confinek = 0.0
        ani_nml%lnk_atomic_no = lnk_atomic_no   ! link atom
        ani_nml%lnk_dis = lnk_dis               ! Methyl C-H distance
        ani_nml%lnk_method = lnk_method
        ani_nml%mlp_charge = 0.0                ! Default: neutral
        ani_nml%mlp_multi = 1                   ! Default: singlet

        if (read_file) then
            rewind 5

            call nmlsrc('mlp',5,ifind)
            if (ifind /= 0) mdin_mlp=.true.

            !Read qmmm namelist
            rewind 5
            if ( mdin_mlp) then
                read(5,nml=mlp)
            else
                write(6, '(1x,a,/)') 'Could not find ani namelist'
                call mexit(6,1)
            endif
        endif

        ani_nml%anitype = anitype
        ani_nml%animask = animask
        ani_nml%ani_natom = ani_natom
        ani_nml%mlp_model = mlp_model
        ani_nml%gpu_id = gpu_id
        ani_nml%mlp_shake = mlp_shake
        ani_nml%mlp_confine = mlp_confine
        if (mlp_confine == 1) then
            ani_nml%confine1 = confine1
            ani_nml%confine2 = confine2
            ani_nml%confinek = confinek

            write(6, *) 'Set confine1 = ', ani_nml%confine1, ' confine2 = ', ani_nml%confine2, ' confinek = ', ani_nml%confinek
        endif

        ! Set charge and multiplicity
        ani_nml%mlp_charge = mlp_charge
        ani_nml%mlp_multi = mlp_multi

        ! Print info if non-default values are used
        if (mlp_charge /= 0.0 .or. mlp_multi /= 1) then
            write(6, '(a,f6.1,a,i2)') ' ML/MM: Using charge = ', mlp_charge, ', multiplicity = ', mlp_multi
        endif

    end subroutine read_mlp_namelist

end module mlp_namelist_read
