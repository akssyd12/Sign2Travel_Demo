package sign2travel.sign2travel_backend.repository;

import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.stereotype.Repository;
import sign2travel.sign2travel_backend.entity.KakaoAccount;

import java.util.Optional;

@Repository
public interface KakaoAccountRepository extends JpaRepository<KakaoAccount, Long> {

    Optional<KakaoAccount> findByKakaoId(Long kakaoId);
}
