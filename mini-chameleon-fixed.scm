(use-modules (guix)
             (guix packages)
             (guix-hpc packages solverstack)
             (guix-science packages hpc-runtime))

(define starpu-fixed
  (package
    (inherit starpu)
    (name "starpu-fixed")
    (arguments
     (list
      #:tests? #f
      #:phases
      #~(modify-phases %standard-phases
          (replace 'bootstrap
            (lambda _
              (invoke "bash" "./autogen.sh"))))))))

(define mini-chameleon-fixed
  ((package-input-rewriting
    `((,starpu . ,starpu-fixed)))
   mini-chameleon))

mini-chameleon-fixed
