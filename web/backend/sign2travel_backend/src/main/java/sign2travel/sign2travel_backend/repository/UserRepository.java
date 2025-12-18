package sign2travel.sign2travel_backend.repository;

import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.stereotype.Repository;
import sign2travel.sign2travel_backend.entity.User;

@Repository
public interface UserRepository extends JpaRepository<User, Long> {
}
